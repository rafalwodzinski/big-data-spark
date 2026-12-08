"""Etap 06: Weryfikacja ponownego wczytania modeli, inferencja i komplet wykresów do sprawozdania.

Skrypt działa WYŁĄCZNIE na wcześniej zapisanych modelach ``PipelineModel``
(bez jakiegokolwiek ponownego treningu) oraz raportach JSON z Etapów 04 i 05:
1. Wczytuje modele Problemu 1 (``models/problem1_lr/``, ``models/problem1_tree/``)
   oraz Problemu 2 (``models/problem2_kmeans/``, ``models/problem2_bisecting/``).
2. Wykonuje pełną inferencję na zbiorze testowym Problemu 1 (``year > 2015``,
   13.20 mln rekordów) oraz na profilach klimatycznych stacji Problemu 2 (13 587 stacji).
3. Porównuje odtworzone metryki z zapisanymi wynikami z ``problem1_metrics.json``
   i ``problem2_metrics.json`` i asercyjnie potwierdza pełną powtarzalność
   (eksportując protokół weryfikacji do ``reports/evaluation_verification.json``).
4. Wylicza rozproszono krzywe ROC i Precision-Recall (100 progów decyzyjnych)
   oraz generuje komplet wysokorozdzielczych wykresów (300 DPI) do sprawozdania
   w katalogu ``reports/figures/``.
"""

from __future__ import annotations

import argparse
import importlib
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from pyspark import StorageLevel
from pyspark.ml import PipelineModel
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.ml.functions import vector_to_array
from pyspark.sql import DataFrame, functions as F

from src.spark_session import create_spark_session, load_config, resolve_path

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logging.getLogger("matplotlib.category").setLevel(logging.WARNING)
logger = logging.getLogger("06_evaluate_and_visualize")

# Dynamiczny import funkcji pomocniczych z etapów 04 i 05 (bez powielania kodu)
p1_mod = importlib.import_module("src.04_problem1_classification")
p2_mod = importlib.import_module("src.05_problem2_clustering")

FIGURE_DPI = 300


def compute_roc_pr_curve_points(
    predictions: DataFrame, num_bins: int = 100
) -> pd.DataFrame:
    """Oblicza punkty krzywych ROC i Precision-Recall rozproszono w Sparku.

    Kwantyzuje prawdopodobieństwo klasy pozytywnej ``P(y=1)`` do ``num_bins``
    kubełków i agreguje zliczenia klas (do drivera trafia maks. 101 wierszy).
    """
    prob_pos = vector_to_array(F.col("probability")).getItem(1)
    bucketed = (
        predictions.select(
            F.col("label").cast("int").alias("label"),
            F.least(
                F.lit(num_bins),
                F.greatest(F.lit(0), F.round(prob_pos * F.lit(num_bins)).cast("int")),
            ).alias("prob_bin"),
        )
        .groupBy("prob_bin")
        .agg(
            F.sum(F.when(F.col("label") == 1, 1).otherwise(0)).alias("pos"),
            F.sum(F.when(F.col("label") == 0, 1).otherwise(0)).alias("neg"),
        )
        .orderBy(F.desc("prob_bin"))
        .toPandas()
    )

    total_pos = int(bucketed["pos"].sum())
    total_neg = int(bucketed["neg"].sum())

    bucketed["tp"] = bucketed["pos"].cumsum()
    bucketed["fp"] = bucketed["neg"].cumsum()
    bucketed["threshold"] = bucketed["prob_bin"] / float(num_bins)
    bucketed["tpr"] = bucketed["tp"] / float(total_pos) if total_pos > 0 else 0.0
    bucketed["fpr"] = bucketed["fp"] / float(total_neg) if total_neg > 0 else 0.0
    bucketed["precision"] = np.where(
        (bucketed["tp"] + bucketed["fp"]) > 0,
        bucketed["tp"] / (bucketed["tp"] + bucketed["fp"]),
        1.0,
    )
    bucketed["recall"] = bucketed["tpr"]

    # Dodanie punktu startowego (0, 0) dla krzywej ROC / (recall=0, precision=1) dla PR
    start_row = pd.DataFrame(
        [
            {
                "prob_bin": num_bins + 1,
                "pos": 0,
                "neg": 0,
                "tp": 0,
                "fp": 0,
                "threshold": 1.01,
                "tpr": 0.0,
                "fpr": 0.0,
                "precision": 1.0,
                "recall": 0.0,
            }
        ]
    )
    return pd.concat([start_row, bucketed], ignore_index=True)


def verify_metric_match(
    saved: dict[str, Any],
    reproduced: dict[str, Any],
    keys: list[str],
    tol: float = 1e-4,
) -> dict[str, Any]:
    """Porównuje wartości zapisane i odtworzone, sprawdzając tolerancję numeryczną."""
    checks = {}
    all_ok = True
    for k in keys:
        v_saved = float(saved[k])
        v_repr = float(reproduced[k])
        diff = abs(v_saved - v_repr)
        ok = diff <= tol
        if not ok:
            all_ok = False
        checks[k] = {
            "saved": round(v_saved, 6),
            "reproduced": round(v_repr, 6),
            "abs_diff": round(diff, 8),
            "passed": ok,
        }
    return {"passed": all_ok, "tolerance": tol, "details": checks}


def plot_hyperparameter_tuning(
    p1_report: dict[str, Any], output_path: Path
) -> None:
    """Generuje wykres wpływu hiperparametrów na wynik walidacyjny PR-AUC dla LR i GBT."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.8))

    # Panel 1: LogisticRegression (regParam × elasticNetParam)
    lr_configs = p1_report["models"]["logistic_regression"]["all_configs"]
    lr_rows = [
        {
            "regParam": c["params"]["regParam"],
            "elasticNetParam": c["params"]["elasticNetParam"],
            "val_pr_auc": c["val_areaUnderPR"],
        }
        for c in lr_configs
    ]
    lr_df = pd.DataFrame(lr_rows).sort_values(["elasticNetParam", "regParam"])

    en_palette = {0.0: "#1f77b4", 0.5: "#ff7f0e", 1.0: "#2ca02c"}
    for en_val, grp in lr_df.groupby("elasticNetParam"):
        lbl = f"elasticNetParam = {en_val:.1f} ({'L2 Ridge' if en_val == 0.0 else 'ElasticNet'})"
        ax1.plot(
            grp["regParam"].astype(str),
            grp["val_pr_auc"],
            marker="o",
            linewidth=2.3,
            markersize=8,
            color=en_palette.get(en_val, "#333333"),
            label=lbl,
        )
        for _, r in grp.iterrows():
            ax1.annotate(
                f"{r['val_pr_auc']:.4f}",
                (str(r["regParam"]), r["val_pr_auc"]),
                textcoords="offset points",
                xytext=(0, 8 if en_val == 0.0 else -15),
                ha="center",
                fontsize=8.5,
            )
    best_lr = lr_df.loc[lr_df["val_pr_auc"].idxmax()]
    ax1.scatter(
        [str(best_lr["regParam"])],
        [best_lr["val_pr_auc"]],
        s=190,
        facecolors="none",
        edgecolors="#d62728",
        linewidths=2.2,
        zorder=5,
        label=f"Najlepsza: reg={best_lr['regParam']}, en={best_lr['elasticNetParam']}",
    )
    ax1.set_ylim(lr_df["val_pr_auc"].min() - 0.012, lr_df["val_pr_auc"].max() + 0.012)
    ax1.set_title("LogisticRegression — wpływ regParam i elasticNetParam", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("Parametr regularyzacji (regParam)")
    ax1.set_ylabel("Walidacyjny PR-AUC (areaUnderPR)")
    ax1.legend(frameon=True, fontsize=8.5, loc="lower left")

    # Panel 2: GBTClassifier (maxIter × maxDepth)
    gbt_configs = p1_report["models"]["gbt_classifier"]["all_configs"]
    gbt_rows = [
        {
            "maxIter": int(c["params"]["maxIter"]),
            "maxDepth": int(c["params"]["maxDepth"]),
            "stepSize": float(c["params"]["stepSize"]),
            "val_pr_auc": c["val_areaUnderPR"],
        }
        for c in gbt_configs
    ]
    gbt_df = pd.DataFrame(gbt_rows).sort_values(["maxDepth", "maxIter"])

    depth_palette = {4: "#4c72b0", 6: "#55a868", 8: "#c44e52"}
    for depth_val, grp in gbt_df.groupby("maxDepth"):
        ax2.plot(
            grp["maxIter"].astype(str),
            grp["val_pr_auc"],
            marker="s",
            linewidth=2.3,
            markersize=8,
            color=depth_palette.get(depth_val, "#333333"),
            label=f"maxDepth = {depth_val}",
        )
        for _, r in grp.iterrows():
            ax2.annotate(
                f"{r['val_pr_auc']:.4f}",
                (str(int(r["maxIter"])), r["val_pr_auc"]),
                textcoords="offset points",
                xytext=(0, 8),
                ha="center",
                fontsize=9,
            )
    best_gbt = gbt_df.loc[gbt_df["val_pr_auc"].idxmax()]
    ax2.scatter(
        [str(int(best_gbt["maxIter"]))],
        [best_gbt["val_pr_auc"]],
        s=190,
        facecolors="none",
        edgecolors="#d62728",
        linewidths=2.2,
        zorder=5,
        label=f"Najlepsza: iter={int(best_gbt['maxIter'])}, depth={int(best_gbt['maxDepth'])}",
    )
    ax2.set_ylim(gbt_df["val_pr_auc"].min() - 0.015, gbt_df["val_pr_auc"].max() + 0.015)
    ax2.set_title("GBTClassifier — wpływ maxIter i maxDepth (stepSize=0.1)", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("Liczba drzew / iteracji (maxIter)")
    ax2.set_ylabel("Walidacyjny PR-AUC (areaUnderPR)")
    ax2.legend(frameon=True, fontsize=8.5, loc="lower right")

    fig.suptitle(
        "Problem 1 — Wpływ hiperparametrów w procesie walidacji (TrainValidationSplit, 10 konfiguracji)",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(output_path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_roc_and_pr_curves(
    lr_curve: pd.DataFrame,
    gbt_curve: pd.DataFrame,
    lr_metrics: dict[str, Any],
    gbt_metrics: dict[str, Any],
    pos_baseline: float,
    output_path: Path,
) -> None:
    """Generuje porównanie krzywych ROC i Precision-Recall dla odtworzonych modeli."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.0))

    # Panel 1: Krzywa ROC
    ax1.plot(
        lr_curve["fpr"],
        lr_curve["tpr"],
        linewidth=2.4,
        color="#4c72b0",
        label=f"LogisticRegression (ROC-AUC = {lr_metrics['roc_auc']:.4f})",
    )
    ax1.plot(
        gbt_curve["fpr"],
        gbt_curve["tpr"],
        linewidth=2.6,
        color="#55a868",
        label=f"GBTClassifier (ROC-AUC = {gbt_metrics['roc_auc']:.4f})",
    )
    ax1.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1.4, label="Klasyfikator losowy (0.5000)")
    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(0.0, 1.02)
    ax1.set_title("Krzywa ROC (Receiver Operating Characteristic)", fontsize=12, fontweight="bold")
    ax1.set_xlabel("False Positive Rate (FPR)")
    ax1.set_ylabel("True Positive Rate (Recall / TPR)")
    ax1.legend(loc="lower right", frameon=True, fontsize=9.5)

    # Panel 2: Krzywa Precision-Recall
    ax2.plot(
        lr_curve["recall"],
        lr_curve["precision"],
        linewidth=2.4,
        color="#4c72b0",
        label=f"LogisticRegression (PR-AUC = {lr_metrics['pr_auc']:.4f})",
    )
    ax2.plot(
        gbt_curve["recall"],
        gbt_curve["precision"],
        linewidth=2.6,
        color="#55a868",
        label=f"GBTClassifier (PR-AUC = {gbt_metrics['pr_auc']:.4f})",
    )
    ax2.axhline(
        pos_baseline,
        linestyle="--",
        color="gray",
        linewidth=1.4,
        label=f"Baseline (częstość klasy 1 = {pos_baseline:.4f})",
    )
    ax2.set_xlim(0.0, 1.0)
    ax2.set_ylim(0.0, 1.02)
    ax2.set_title("Krzywa Precision-Recall (kluczowa dla klas niezbalansowanych)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Recall (Czułość)")
    ax2.set_ylabel("Precision (Precyzja)")
    ax2.legend(loc="lower left", frameon=True, fontsize=9.5)

    fig.suptitle(
        "Problem 1 (Klasyfikacja is_rain) — Krzywe ROC i PR odtworzone z zapisanych modeli (N = 13.20 mln)",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(output_path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Weryfikacja zapisanych modeli (bez ponownego treningu) i generacja wykresów."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Ścieżka do centralnego pliku konfiguracyjnego YAML.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    paths_cfg = cfg["paths"]
    split_cfg = cfg["split"]
    cls_cfg = cfg["ml"]["classification"]
    clu_cfg = cfg["ml"]["clustering"]

    clean_parquet = resolve_path(paths_cfg["clean_parquet"])
    profiles_parquet = resolve_path(paths_cfg["station_profiles_parquet"])
    p1_lr_path = resolve_path(paths_cfg["problem1_lr_model"])
    p1_tree_path = resolve_path(paths_cfg["problem1_tree_model"])
    p2_km_path = resolve_path(paths_cfg["problem2_kmeans_model"])
    p2_bkm_path = resolve_path(paths_cfg["problem2_bisecting_model"])

    p1_json_path = resolve_path(paths_cfg["problem1_metrics_json"])
    p2_json_path = resolve_path(paths_cfg["problem2_metrics_json"])
    verify_json_path = resolve_path(
        paths_cfg.get("evaluation_verification_json", "reports/evaluation_verification.json")
    )
    figures_dir = resolve_path(paths_cfg["figures_dir"])
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Sprawdzenie obecności wszystkich zapisanych modeli i raportów JSON
    for req_path in [
        clean_parquet,
        profiles_parquet,
        p1_lr_path,
        p1_tree_path,
        p2_km_path,
        p2_bkm_path,
        p1_json_path,
        p2_json_path,
    ]:
        if not req_path.exists():
            raise FileNotFoundError(f"Brak wymaganego artefaktu do weryfikacji: {req_path}")

    with p1_json_path.open("r", encoding="utf-8") as fh:
        p1_report = json.load(fh)
    with p2_json_path.open("r", encoding="utf-8") as fh:
        p2_report = json.load(fh)

    t_start = time.perf_counter()
    spark = create_spark_session(config=cfg, app_name="GSOD_06_Evaluate_And_Visualize")

    test_df: DataFrame | None = None
    stations_df: DataFrame | None = None

    try:
        # =====================================================================
        # CZĘŚĆ 1: Weryfikacja Problem 1 (inferencja z zapisanych modeli na teście)
        # =====================================================================
        logger.info("=== CZĘŚĆ 1: Wczytywanie zapisanych modeli Problemu 1 ===")
        t_p1 = time.perf_counter()

        reloaded_lr = PipelineModel.load(str(p1_lr_path))
        reloaded_gbt = PipelineModel.load(str(p1_tree_path))
        logger.info("Wczytano PipelineModel z %s oraz %s.", p1_lr_path, p1_tree_path)

        df_clean = spark.read.parquet(str(clean_parquet))
        target_col = str(cls_cfg["target_column"])
        leakage_cols = [c for c in cls_cfg["excluded_leakage_columns"] if c in df_clean.columns]
        numeric_features = list(cls_cfg["numeric_features"])
        cyclical_features = list(cls_cfg["cyclical_features"])
        categorical_features = list(cls_cfg["categorical_features"])
        train_end_year = int(split_cfg["train_end_year"])

        df_feat = p1_mod.add_stateless_domain_features(
            df_clean.drop(*leakage_cols), target_col=target_col
        )
        model_cols = ["label"] + numeric_features + cyclical_features + categorical_features
        test_df = (
            df_feat.filter(F.col("year") > F.lit(train_end_year))
            .select(*model_cols)
            .filter(F.col("label").isNotNull())
            .persist(StorageLevel.MEMORY_AND_DISK)
        )
        n_test = test_df.count()
        logger.info("Zbiór testowy Problemu 1 utrwalony do inferencji: %d rekordów.", n_test)

        # Inferencja i weryfikacja LogisticRegression
        logger.info("Uruchamianie inferencji odtworzonego LogisticRegression...")
        lr_preds = reloaded_lr.transform(test_df)
        lr_reproduced = p1_mod.evaluate_binary_predictions(lr_preds)
        lr_curve = compute_roc_pr_curve_points(lr_preds, num_bins=100)

        # Inferencja i weryfikacja GBTClassifier
        logger.info("Uruchamianie inferencji odtworzonego GBTClassifier...")
        gbt_preds = reloaded_gbt.transform(test_df)
        gbt_reproduced = p1_mod.evaluate_binary_predictions(gbt_preds)
        gbt_curve = compute_roc_pr_curve_points(gbt_preds, num_bins=100)

        p1_infer_seconds = round(time.perf_counter() - t_p1, 2)

        metric_keys = [
            "roc_auc",
            "pr_auc",
            "accuracy",
            "balanced_accuracy",
            "precision",
            "recall",
            "f1_score",
            "specificity",
        ]
        saved_lr_m = p1_report["models"]["logistic_regression"]["test_metrics"]
        saved_gbt_m = p1_report["models"]["gbt_classifier"]["test_metrics"]

        lr_check = verify_metric_match(saved_lr_m, lr_reproduced, metric_keys, tol=1e-4)
        gbt_check = verify_metric_match(saved_gbt_m, gbt_reproduced, metric_keys, tol=1e-4)
        lr_cm_exact = saved_lr_m["confusion_matrix"] == lr_reproduced["confusion_matrix"]
        gbt_cm_exact = saved_gbt_m["confusion_matrix"] == gbt_reproduced["confusion_matrix"]

        logger.info(
            "Weryfikacja Problem 1 (czas %.2f s): LR metryki=%s (CM=%s), GBT metryki=%s (CM=%s)",
            p1_infer_seconds,
            lr_check["passed"],
            lr_cm_exact,
            gbt_check["passed"],
            gbt_cm_exact,
        )

        # Zwolnienie pamięci test_df przed częścią 2
        test_df.unpersist(blocking=True)
        test_df = None

        # =====================================================================
        # CZĘŚĆ 2: Weryfikacja Problem 2 (inferencja z zapisanych modeli na stacjach)
        # =====================================================================
        logger.info("=== CZĘŚĆ 2: Wczytywanie zapisanych modeli Problemu 2 ===")
        t_p2 = time.perf_counter()

        reloaded_km = PipelineModel.load(str(p2_km_path))
        reloaded_bkm = PipelineModel.load(str(p2_bkm_path))
        logger.info("Wczytano PipelineModel z %s oraz %s.", p2_km_path, p2_bkm_path)

        stations_df = spark.read.parquet(str(profiles_parquet)).cache()
        n_stations = stations_df.count()
        logger.info("Wczytano profile stacji Problemu 2: %d stacji.", n_stations)

        clu_eval = ClusteringEvaluator(
            predictionCol="prediction",
            featuresCol="features",
            metricName="silhouette",
            distanceMeasure="squaredEuclidean",
        )

        km_preds = reloaded_km.transform(stations_df)
        km_sil_repr = float(clu_eval.evaluate(km_preds))
        km_sizes_repr = sorted(
            int(r["count"]) for r in km_preds.groupBy("prediction").count().collect()
        )

        bkm_preds = reloaded_bkm.transform(stations_df)
        bkm_sil_repr = float(clu_eval.evaluate(bkm_preds))
        bkm_sizes_repr = sorted(
            int(r["count"]) for r in bkm_preds.groupBy("prediction").count().collect()
        )
        p2_infer_seconds = round(time.perf_counter() - t_p2, 2)

        saved_km = p2_report["best_models"]["kmeans"]
        saved_bkm = p2_report["best_models"]["bisecting_kmeans"]

        km_sil_diff = abs(float(saved_km["best_silhouette"]) - km_sil_repr)
        bkm_sil_diff = abs(float(saved_bkm["best_silhouette"]) - bkm_sil_repr)
        km_sizes_saved = sorted(
            int(p["station_count"]) for p in saved_km["cluster_profiles"]
        )
        bkm_sizes_saved = sorted(
            int(p["station_count"]) for p in saved_bkm["cluster_profiles"]
        )

        km_ok = (km_sil_diff <= 1e-4) and (km_sizes_saved == km_sizes_repr)
        bkm_ok = (bkm_sil_diff <= 1e-4) and (bkm_sizes_saved == bkm_sizes_repr)
        logger.info(
            "Weryfikacja Problem 2 (czas %.2f s): KMeans=%s (sil=%.6f, diff=%.2e), "
            "BisectingKMeans=%s (sil=%.6f, diff=%.2e)",
            p2_infer_seconds,
            km_ok,
            km_sil_repr,
            km_sil_diff,
            bkm_ok,
            bkm_sil_repr,
            bkm_sil_diff,
        )

        # Dane geograficzne i profile z odtworzonego zwycięzcy Problemu 2
        winner_algo = p2_report["winner_by_silhouette"]["algorithm"]
        winner_k = int(p2_report["winner_by_silhouette"]["best_k"])
        winner_preds = km_preds if winner_algo == "KMeans" else bkm_preds
        stations_geo_pdf = (
            winner_preds.filter(F.col("LAT").isNotNull() & F.col("LON").isNotNull())
            .select("LAT", "LON", "prediction")
            .toPandas()
        )

        # =====================================================================
        # CZĘŚĆ 3: Generowanie kompletu wykresów (300 DPI) do sprawozdania
        # =====================================================================
        logger.info("=== CZĘŚĆ 3: Generowanie kompletu wykresów (300 DPI) w %s ===", figures_dir)

        # Wykresy Problem 1
        fig_p1_comp = figures_dir / "06_problem1_model_comparison.png"
        fig_p1_imp = figures_dir / "07_problem1_feature_importance.png"
        fig_p1_tune = figures_dir / "11_problem1_hyperparameter_tuning.png"
        fig_p1_roc_pr = figures_dir / "12_problem1_roc_pr_curves.png"

        p1_mod.plot_model_comparison(lr_reproduced, gbt_reproduced, output_path=fig_p1_comp)
        p1_mod.plot_feature_importances(
            p1_report["models"]["logistic_regression"]["top_coefficients"],
            p1_report["models"]["gbt_classifier"]["top_feature_importances"],
            output_path=fig_p1_imp,
        )
        plot_hyperparameter_tuning(p1_report, output_path=fig_p1_tune)

        cm_gbt = gbt_reproduced["confusion_matrix"]
        pos_baseline = (cm_gbt["tp"] + cm_gbt["fn"]) / float(cm_gbt["total"])
        plot_roc_and_pr_curves(
            lr_curve=lr_curve,
            gbt_curve=gbt_curve,
            lr_metrics=lr_reproduced,
            gbt_metrics=gbt_reproduced,
            pos_baseline=pos_baseline,
            output_path=fig_p1_roc_pr,
        )

        # Wykresy Problem 2
        fig_p2_elbow = figures_dir / "08_problem2_elbow_silhouette.png"
        fig_p2_prof = figures_dir / "09_problem2_cluster_profiles.png"
        fig_p2_map = figures_dir / "10_problem2_climate_world_map.png"

        grid_pdf = pd.DataFrame(p2_report["all_configurations"])
        winner_key = "kmeans" if winner_algo == "KMeans" else "bisecting_kmeans"
        winner_profiles_pdf = pd.DataFrame(
            p2_report["best_models"][winner_key]["cluster_profiles"]
        )
        feature_cols = list(clu_cfg["feature_columns"])

        p2_mod.plot_elbow_and_silhouette(grid_pdf, output_path=fig_p2_elbow)
        p2_mod.plot_cluster_profiles_heatmap(
            winner_profiles_pdf,
            feature_cols=feature_cols,
            algo_name=winner_algo,
            best_k=winner_k,
            output_path=fig_p2_prof,
        )
        p2_mod.plot_climate_world_map(
            stations_geo_pdf,
            winner_profiles_pdf,
            algo_name=winner_algo,
            best_k=winner_k,
            output_path=fig_p2_map,
        )

        # =====================================================================
        # CZĘŚĆ 4: Zapis raportu weryfikacji reprodukowalności JSON + asercja DoD
        # =====================================================================
        all_passed = all(
            [lr_check["passed"], gbt_check["passed"], lr_cm_exact, gbt_cm_exact, km_ok, bkm_ok]
        )
        elapsed_total = round(time.perf_counter() - t_start, 2)

        verification_report: dict[str, Any] = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "retraining_performed": False,
            "execution_time_seconds": elapsed_total,
            "all_checks_passed": all_passed,
            "problem1_verification": {
                "inference_time_seconds": p1_infer_seconds,
                "test_rows_evaluated": n_test,
                "logistic_regression": {
                    "model_loaded_from": str(p1_lr_path),
                    "metrics_match": lr_check,
                    "confusion_matrix_exact_match": lr_cm_exact,
                },
                "gbt_classifier": {
                    "model_loaded_from": str(p1_tree_path),
                    "metrics_match": gbt_check,
                    "confusion_matrix_exact_match": gbt_cm_exact,
                },
            },
            "problem2_verification": {
                "inference_time_seconds": p2_infer_seconds,
                "stations_evaluated": n_stations,
                "kmeans": {
                    "model_loaded_from": str(p2_km_path),
                    "k": int(saved_km["best_k"]),
                    "saved_silhouette": saved_km["best_silhouette"],
                    "reproduced_silhouette": round(km_sil_repr, 6),
                    "abs_diff": round(km_sil_diff, 8),
                    "cluster_sizes_exact_match": km_sizes_saved == km_sizes_repr,
                    "passed": km_ok,
                },
                "bisecting_kmeans": {
                    "model_loaded_from": str(p2_bkm_path),
                    "k": int(saved_bkm["best_k"]),
                    "saved_silhouette": saved_bkm["best_silhouette"],
                    "reproduced_silhouette": round(bkm_sil_repr, 6),
                    "abs_diff": round(bkm_sil_diff, 8),
                    "cluster_sizes_exact_match": bkm_sizes_saved == bkm_sizes_repr,
                    "passed": bkm_ok,
                },
            },
            "generated_figures": [
                str(fig_p1_comp),
                str(fig_p1_imp),
                str(fig_p1_tune),
                str(fig_p1_roc_pr),
                str(fig_p2_elbow),
                str(fig_p2_prof),
                str(fig_p2_map),
            ],
        }

        with verify_json_path.open("w", encoding="utf-8") as fh:
            json.dump(verification_report, fh, indent=2, ensure_ascii=False)
        logger.info("Zapisano raport weryfikacji do: %s", verify_json_path)

        if not all_passed:
            raise AssertionError(
                "Błąd weryfikacji reprodukowalności! Szczegóły w reports/evaluation_verification.json."
            )

        logger.info(
            "Etap 06 zakończony w %.2f s — wszystkie 4 zapisane modele odtworzyły "
            "100%% identyczne metryki bez ponownego treningu!",
            elapsed_total,
        )

    finally:
        if test_df is not None:
            test_df.unpersist(blocking=True)
        if stations_df is not None:
            stations_df.unpersist(blocking=True)
        spark.stop()
        logger.info("Sesja SparkSession została poprawnie zamknięta.")


if __name__ == "__main__":
    main()
