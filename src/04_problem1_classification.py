"""Etap 04 (Problem 1): Uczenie nadzorowane — klasyfikacja wystąpienia opadu deszczu (is_rain).

Buduje powtarzalny potok ML w ``pyspark.ml`` porównujący dwa różne algorytmy klasyfikacji:
- **Model A:** ``LogisticRegression`` (ze skalowaniem ``StandardScaler`` i regularyzacją ElasticNet),
- **Model B:** ``GBTClassifier`` (Gradient-Boosted Trees).

Kluczowe założenia metodologiczne (brak wycieku danych — zero data leakage):
1. Wykluczenie wszystkich kolumn stanowiących wyciek celu z tego samego dnia
   (``PRCP``, ``PRCP_FLAG`` oraz pozostałe flagi ``FRSHTT``: ``is_fog``, ``is_snow``,
   ``is_hail``, ``is_thunder``, ``is_tornado``).
2. Podział czasowy na zbiór treningowy (``year <= 2015``) i testowy (``year > 2015``)
   wykonywany **przed** jakąkolwiek imputacją, kodowaniem czy skalowaniem.
3. Wyznaczenie wag klas (``class_weight``) **wyłącznie** na zbiorze treningowym.
4. Zamknięcie wszystkich transformatorów uczących się z danych (``Imputer``,
   ``StringIndexer``, ``OneHotEncoder``, ``VectorAssembler``, ``StandardScaler``)
   wewnątrz ``pyspark.ml.Pipeline`` i strojenie hiperparametrów przez
   ``TrainValidationSplit`` + ``ParamGridBuilder`` na zbiorze treningowym.
5. Utrwalenie zbioru treningowego (``.persist(StorageLevel.MEMORY_AND_DISK)``) przed
   tuningiem i gwarantowane ``.unpersist()`` w bloku ``finally``.
6. Pełna ocena na zbiorze testowym (Precision, Recall, F1-Score, ROC-AUC, PR-AUC,
   Accuracy, Confusion Matrix) oraz zapis wytrenowanych ``PipelineModel`` i raportu JSON.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from pyspark import StorageLevel
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.classification import GBTClassifier, LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import (
    Imputer,
    OneHotEncoder,
    StandardScaler,
    StringIndexer,
    VectorAssembler,
)
from pyspark.ml.tuning import ParamGridBuilder, TrainValidationSplit
from pyspark.sql import DataFrame, functions as F
from pyspark.sql.types import DoubleType

from src.spark_session import create_spark_session, load_config, resolve_path

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("04_problem1_classification")


def add_stateless_domain_features(df: DataFrame, target_col: str) -> DataFrame:
    """Dodaje deterministyczne, bezstanowe cechy domenowe i cykliczne (wiersz-po-wierszu).

    Funkcja nie używa żadnych statystyk globalnych ze zbioru (nie ma ryzyka data leakage):
    - zamienia wykryty w EDA kod braku wysokości stacji ``ELEV_M < -500`` na ``NULL``,
    - wylicza cechy domenowe: ``temp_range = MAX - MIN`` (amplituda dobowa, koreluje z
      zachmurzeniem) oraz ``dew_depression = TEMP - DEWP`` (fizyczny wskaźnik wilgotności),
    - koduje cyklicznie miesiąc i dzień roku (``sin``/``cos``),
    - wyznacza strefę szerokości geograficznej ``lat_band`` (do kodowania kategorycznego).
    """
    two_pi = 2.0 * math.pi

    df_feat = (
        df.withColumn(
            "ELEV_M",
            F.when(F.col("ELEV_M") < F.lit(-500.0), F.lit(None)).otherwise(F.col("ELEV_M")),
        )
        .withColumn("temp_range", F.col("MAX") - F.col("MIN"))
        .withColumn("dew_depression", F.col("TEMP") - F.col("DEWP"))
        .withColumn("month_sin", F.sin(F.lit(two_pi) * F.col("month") / F.lit(12.0)))
        .withColumn("month_cos", F.cos(F.lit(two_pi) * F.col("month") / F.lit(12.0)))
        .withColumn("doy_sin", F.sin(F.lit(two_pi) * F.col("day_of_year") / F.lit(365.25)))
        .withColumn("doy_cos", F.cos(F.lit(two_pi) * F.col("day_of_year") / F.lit(365.25)))
        .withColumn(
            "lat_band",
            F.when(F.col("LAT").isNull(), F.lit("unknown"))
            .when(F.col("LAT") >= 60.0, F.lit("polar_north"))
            .when(F.col("LAT") >= 35.0, F.lit("temperate_north"))
            .when(F.col("LAT") >= 23.5, F.lit("subtropical_north"))
            .when(F.col("LAT") > -23.5, F.lit("tropical"))
            .when(F.col("LAT") > -35.0, F.lit("subtropical_south"))
            .when(F.col("LAT") > -60.0, F.lit("temperate_south"))
            .otherwise(F.lit("polar_south")),
        )
        .withColumn("label", F.col(target_col).cast(DoubleType()))
    )
    return df_feat


def compute_train_class_weights(train_df: DataFrame) -> tuple[DataFrame, dict[str, Any]]:
    """Wyznacza zbalansowane wagi klas WYŁĄCZNIE na zbiorze treningowym.

    Wzór zbalansowany: ``w_c = N_train / (2 * N_c)``.
    Dzięki temu klasa mniejszościowa (``is_rain = 1``) otrzymuje wyższą wagę bez
    używania jakiejkolwiek informacji ze zbioru testowego.
    """
    counts_rows = train_df.groupBy("label").count().collect()
    counts = {float(r["label"]): int(r["count"]) for r in counts_rows}
    n_neg = counts.get(0.0, 0)
    n_pos = counts.get(1.0, 0)
    n_total = n_neg + n_pos

    w_neg = n_total / (2.0 * n_neg) if n_neg > 0 else 1.0
    w_pos = n_total / (2.0 * n_pos) if n_pos > 0 else 1.0

    weighted_train = train_df.withColumn(
        "class_weight",
        F.when(F.col("label") == 1.0, F.lit(float(w_pos))).otherwise(F.lit(float(w_neg))),
    )

    info = {
        "train_total": n_total,
        "train_neg_count": n_neg,
        "train_pos_count": n_pos,
        "train_pos_rate_pct": round(n_pos / n_total * 100.0, 4) if n_total > 0 else 0.0,
        "weight_class_0": round(w_neg, 6),
        "weight_class_1": round(w_pos, 6),
    }
    return weighted_train, info


def build_preprocessing_stages(
    numeric_cols: list[str],
    cyclical_cols: list[str],
    categorical_cols: list[str],
    imputer_strategy: str = "median",
    imputer_rel_error: float = 0.01,
    include_scaler: bool = False,
) -> tuple[list[Any], str]:
    """Buduje listę etapów preprocessingu zamykanych wewnątrz ``pyspark.ml.Pipeline``."""
    imputed_cols = [f"{c}_imp" for c in numeric_cols]
    imputer = Imputer(
        strategy=imputer_strategy,
        relativeError=imputer_rel_error,
        inputCols=numeric_cols,
        outputCols=imputed_cols,
    )

    stages: list[Any] = [imputer]
    encoded_cols: list[str] = []

    for cat_col in categorical_cols:
        idx_col = f"{cat_col}_idx"
        ohe_col = f"{cat_col}_ohe"
        stages.append(
            StringIndexer(
                inputCol=cat_col,
                outputCol=idx_col,
                handleInvalid="keep",
            )
        )
        stages.append(
            OneHotEncoder(
                inputCol=idx_col,
                outputCol=ohe_col,
                handleInvalid="keep",
                dropLast=True,
            )
        )
        encoded_cols.append(ohe_col)

    assembler_inputs = imputed_cols + cyclical_cols + encoded_cols
    stages.append(
        VectorAssembler(
            inputCols=assembler_inputs,
            outputCol="raw_features",
            handleInvalid="skip",
        )
    )

    features_col = "raw_features"
    if include_scaler:
        stages.append(
            StandardScaler(
                inputCol="raw_features",
                outputCol="scaled_features",
                withMean=True,
                withStd=True,
            )
        )
        features_col = "scaled_features"

    return stages, features_col


def extract_feature_names_from_predictions(
    predictions_df: DataFrame, features_col: str
) -> list[str]:
    """Odczytuje nazwy cech z metadanych wektora ML (VectorAssembler)."""
    meta = predictions_df.schema[features_col].metadata
    ml_attr = meta.get("ml_attr", {}).get("attrs", {})
    indexed: dict[int, str] = {}
    for attr_type in ("numeric", "binary", "nominal"):
        for entry in ml_attr.get(attr_type, []):
            indexed[int(entry["idx"])] = str(entry["name"])
    return [indexed[i] for i in sorted(indexed.keys())]


def evaluate_binary_predictions(predictions: DataFrame) -> dict[str, Any]:
    """Oblicza pełen zestaw miar klasyfikacji binarnej oraz macierz pomyłek."""
    roc_eval = BinaryClassificationEvaluator(
        labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderROC"
    )
    pr_eval = BinaryClassificationEvaluator(
        labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderPR"
    )

    roc_auc = float(roc_eval.evaluate(predictions))
    pr_auc = float(pr_eval.evaluate(predictions))

    cm_rows = (
        predictions.groupBy("label", "prediction")
        .count()
        .collect()
    )
    cm = {(int(r["label"]), int(r["prediction"])): int(r["count"]) for r in cm_rows}
    tn = cm.get((0, 0), 0)
    fp = cm.get((0, 1), 0)
    fn = cm.get((1, 0), 0)
    tp = cm.get((1, 1), 0)
    total = tn + fp + fn + tp

    accuracy = (tp + tn) / total if total > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    balanced_accuracy = 0.5 * (recall + specificity)

    return {
        "roc_auc": round(roc_auc, 6),
        "pr_auc": round(pr_auc, 6),
        "accuracy": round(accuracy, 6),
        "balanced_accuracy": round(balanced_accuracy, 6),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1_score": round(f1, 6),
        "specificity": round(specificity, 6),
        "confusion_matrix": {
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
            "total": total,
        },
    }


def extract_tvs_trials(
    tvs_model, param_grid: list[dict[Any, Any]], metric_name: str
) -> list[dict[str, Any]]:
    """Zwraca uporządkowaną listę wszystkich konfiguracji ocenionych w TrainValidationSplit."""
    trials = []
    for idx, (param_map, score) in enumerate(
        zip(param_grid, tvs_model.validationMetrics), start=1
    ):
        clean_params = {param.name: val for param, val in param_map.items()}
        trials.append(
            {
                "config_id": idx,
                "params": clean_params,
                f"val_{metric_name}": round(float(score), 6),
            }
        )
    trials.sort(key=lambda item: item[f"val_{metric_name}"], reverse=True)
    return trials


def plot_model_comparison(
    metrics_lr: dict[str, Any],
    metrics_gbt: dict[str, Any],
    output_path: Path,
) -> None:
    """Generuje porównanie metryk testowych oraz macierze pomyłek obu modeli."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.5))

    # Panel 1: Porównanie głównych metryk klasyfikacji
    metric_keys = ["roc_auc", "pr_auc", "f1_score", "precision", "recall", "accuracy"]
    metric_labels = ["ROC-AUC", "PR-AUC", "F1-Score", "Precision", "Recall", "Accuracy"]
    comp_df = pd.DataFrame(
        {
            "Metryka": metric_labels * 2,
            "Wartość": [metrics_lr[k] for k in metric_keys]
            + [metrics_gbt[k] for k in metric_keys],
            "Model": ["LogisticRegression"] * len(metric_keys)
            + ["GBTClassifier"] * len(metric_keys),
        }
    )

    sns.barplot(
        data=comp_df,
        x="Metryka",
        y="Wartość",
        hue="Model",
        palette=["#4c72b0", "#55a868"],
        ax=axes[0],
    )
    for container in axes[0].containers:
        axes[0].bar_label(container, fmt="%.3f", padding=2, fontsize=8)
    axes[0].set_ylim(0, 1.16)
    axes[0].set_title("Porównanie metryk na zbiorze testowym", fontsize=11.5, fontweight="bold")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Wartość metryki")
    axes[0].tick_params(axis="x", rotation=25)
    axes[0].legend(frameon=True, loc="upper center", ncol=2)

    # Panel 2 i 3: Macierze pomyłek (znormalizowane wierszami + liczby w mln)
    for ax, title, m in [
        (axes[1], "Confusion Matrix — LogisticRegression", metrics_lr),
        (axes[2], "Confusion Matrix — GBTClassifier", metrics_gbt),
    ]:
        cm = m["confusion_matrix"]
        mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]], dtype=float)
        row_sums = mat.sum(axis=1, keepdims=True)
        norm = np.divide(mat, row_sums, out=np.zeros_like(mat), where=row_sums != 0)
        annot = np.array(
            [
                [
                    f"{int(mat[i, j]):,}\n({norm[i, j] * 100:.1f}%)".replace(",", " ")
                    for j in range(2)
                ]
                for i in range(2)
            ]
        )
        sns.heatmap(
            norm,
            annot=annot,
            fmt="",
            cmap="Blues",
            vmin=0.0,
            vmax=1.0,
            cbar=False,
            xticklabels=["Pred: 0 (Brak)", "Pred: 1 (Deszcz)"],
            yticklabels=["Rzecz: 0 (Brak)", "Rzecz: 1 (Deszcz)"],
            annot_kws={"size": 10},
            ax=ax,
        )
        ax.set_title(title, fontsize=11.5, fontweight="bold")

    fig.suptitle(
        "Problem 1 (Klasyfikacja is_rain) — Porównanie modeli na zbiorze testowym (2016–2019)",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_feature_importances(
    lr_coefs: list[dict[str, Any]],
    gbt_importances: list[dict[str, Any]],
    output_path: Path,
) -> None:
    """Generuje porównanie najważniejszych cech dla LR (|współczynnik|) i GBT (importance)."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.2))

    # Top 12 cech wg |współczynnik| dla LogisticRegression (cechy są ustandaryzowane)
    lr_df = pd.DataFrame(lr_coefs).head(12).iloc[::-1]
    colors_lr = ["#d62728" if v < 0 else "#1f77b4" for v in lr_df["coefficient"]]
    ax1.barh(lr_df["feature"], lr_df["coefficient"], color=colors_lr, alpha=0.88)
    ax1.axvline(0.0, color="black", linewidth=0.9)
    ax1.set_title(
        "LogisticRegression — Top 12 ustandaryzowanych współczynników\n(niebieski: ↑ szansa deszczu, czerwony: ↓)",
        fontsize=11,
        fontweight="bold",
    )
    ax1.set_xlabel("Współczynnik modelu (β)")

    # Top 12 cech wg ważności dla GBTClassifier
    gbt_df = pd.DataFrame(gbt_importances).head(12).iloc[::-1]
    ax2.barh(
        gbt_df["feature"],
        gbt_df["importance"],
        color=sns.color_palette("crest", len(gbt_df)),
    )
    ax2.set_title(
        "GBTClassifier — Top 12 najważniejszych cech (Feature Importance)",
        fontsize=11,
        fontweight="bold",
    )
    ax2.set_xlabel("Ważność cechy")

    plt.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Problem 1: Klasyfikacja wystąpienia opadu deszczu (is_rain) w PySpark ML."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Ścieżka do centralnego pliku konfiguracyjnego YAML.",
    )
    parser.add_argument(
        "--sample-fraction",
        type=float,
        default=1.0,
        help="Ułamek danych do szybkiego testu (domyślnie 1.0 = pełny zbiór 42.5 mln rekordów).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    seed = int(cfg["project"]["random_seed"])
    paths_cfg = cfg["paths"]
    split_cfg = cfg["split"]
    ml_cfg = cfg["ml"]
    cls_cfg = ml_cfg["classification"]

    input_path = resolve_path(paths_cfg["clean_parquet"])
    lr_model_path = resolve_path(paths_cfg["problem1_lr_model"])
    tree_model_path = resolve_path(paths_cfg["problem1_tree_model"])
    metrics_json_path = resolve_path(paths_cfg["problem1_metrics_json"])
    reports_dir = resolve_path(paths_cfg["reports_dir"])
    figures_dir = resolve_path(paths_cfg["figures_dir"])

    target_col = str(cls_cfg["target_column"])
    excluded_leakage = list(cls_cfg["excluded_leakage_columns"])
    numeric_features = list(cls_cfg["numeric_features"])
    cyclical_features = list(cls_cfg["cyclical_features"])
    categorical_features = list(cls_cfg["categorical_features"])
    imputer_strategy = str(cls_cfg.get("imputer_strategy", "median"))
    imputer_rel_error = float(cls_cfg.get("imputer_relative_error", 0.01))
    use_class_weights = bool(cls_cfg.get("use_class_weights", True))
    selection_metric = str(cls_cfg.get("selection_metric", "areaUnderPR"))
    train_end_year = int(split_cfg["train_end_year"])
    val_train_ratio = float(ml_cfg.get("validation_train_ratio", 0.80))
    parallelism = int(ml_cfg.get("parallelism", 2))

    if not input_path.exists():
        raise FileNotFoundError(f"Nie znaleziono zbioru wejściowego: {input_path}")

    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    lr_model_path.parent.mkdir(parents=True, exist_ok=True)

    t_total_start = time.perf_counter()
    spark = create_spark_session(config=cfg, app_name="GSOD_04_Problem1_Classification")

    train_cached: DataFrame | None = None
    shuffle_partitions = int(cfg["spark"].get("shuffle_partitions", 64))

    try:
        logger.info("Wczytywanie oczyszczonego zbioru z: %s", input_path)
        df = spark.read.parquet(str(input_path))

        if 0.0 < args.sample_fraction < 1.0:
            logger.warning(
                "TRYB PRÓBKI (--sample-fraction=%.4f): wyniki służą wyłącznie do testu potoku!",
                args.sample_fraction,
            )
            df = df.sample(withReplacement=False, fraction=args.sample_fraction, seed=seed)

        # 1. Jawne wykluczenie kolumn powodujących wyciek celu (target leakage)
        leakage_present = [c for c in excluded_leakage if c in df.columns]
        logger.info("Wykluczanie kolumn target leakage: %s", leakage_present)
        df_no_leak = df.drop(*leakage_present)

        # 2. Bezstanowa inżynieria cech domenowych i cyklicznych
        df_featured = add_stateless_domain_features(df_no_leak, target_col=target_col)

        # Zawężenie wyłącznie do kolumn potrzebnych w potoku (oszczędność RAM w cache)
        model_input_cols = (
            ["year", "label"] + numeric_features + cyclical_features + categorical_features
        )
        df_selected = df_featured.select(*model_input_cols).filter(F.col("label").isNotNull())

        # 3. Podział czasowy PRZED jakąkolwiek imputacją, skalowaniem czy wyznaczaniem wag klas
        logger.info(
            "Podział czasowy danych: train (year <= %d) vs test (year > %d)...",
            train_end_year,
            train_end_year,
        )
        train_raw = df_selected.filter(F.col("year") <= F.lit(train_end_year)).drop("year")
        test_df = df_selected.filter(F.col("year") > F.lit(train_end_year)).drop("year")

        # 4. Wyznaczenie wag klas WYŁĄCZNIE na zbiorze treningowym
        if use_class_weights:
            train_weighted, weight_info = compute_train_class_weights(train_raw)
        else:
            train_weighted = train_raw.withColumn("class_weight", F.lit(1.0))
            weight_info = {"use_class_weights": False}

        # 5. Utrwalenie WYŁĄCZNIE zbioru treningowego (StorageLevel.MEMORY_AND_DISK
        #    oraz repartition(64) dla mniejszych partycji roboczych i niższego szczytu RAM).
        #    Zbiór testowy czytany jest z Parquet dopiero na etapie finalnej ewaluacji.
        logger.info(
            "Utrwalanie zbioru treningowego w StorageLevel.MEMORY_AND_DISK (%d partycji)...",
            shuffle_partitions,
        )
        train_cached = train_weighted.repartition(shuffle_partitions).persist(
            StorageLevel.MEMORY_AND_DISK
        )

        n_train = train_cached.count()
        n_test = test_df.count()
        logger.info(
            "Rozmiar zbiorów: train=%d (%.2f%%), test=%d (%.2f%%); wagi klas: w0=%.4f, w1=%.4f",
            n_train,
            n_train / (n_train + n_test) * 100.0,
            n_test,
            n_test / (n_train + n_test) * 100.0,
            weight_info.get("weight_class_0", 1.0),
            weight_info.get("weight_class_1", 1.0),
        )

        # Wspólny ewaluator selekcji hiperparametrów (PR-AUC dla klas niezbalansowanych)
        tvs_evaluator = BinaryClassificationEvaluator(
            labelCol="label",
            rawPredictionCol="rawPrediction",
            metricName=selection_metric,
        )

        # =====================================================================
        # MODEL A: LogisticRegression (ze StandardScaler wewnątrz Pipeline)
        # =====================================================================
        logger.info("=== MODEL A: LogisticRegression + TrainValidationSplit ===")
        t_lr = time.perf_counter()
        lr_stages, lr_feat_col = build_preprocessing_stages(
            numeric_cols=numeric_features,
            cyclical_cols=cyclical_features,
            categorical_cols=categorical_features,
            imputer_strategy=imputer_strategy,
            imputer_rel_error=imputer_rel_error,
            include_scaler=True,
        )
        lr_est = LogisticRegression(
            labelCol="label",
            featuresCol=lr_feat_col,
            weightCol="class_weight" if use_class_weights else None,
        )
        lr_pipeline = Pipeline(stages=lr_stages + [lr_est])

        lr_grid_cfg = cls_cfg["logistic_regression"]
        lr_param_grid = (
            ParamGridBuilder()
            .addGrid(lr_est.regParam, [float(x) for x in lr_grid_cfg["reg_param"]])
            .addGrid(
                lr_est.elasticNetParam, [float(x) for x in lr_grid_cfg["elastic_net_param"]]
            )
            .addGrid(lr_est.maxIter, [int(x) for x in lr_grid_cfg["max_iter"]])
            .build()
        )
        logger.info("Liczba konfiguracji LogisticRegression w siatce: %d", len(lr_param_grid))

        lr_tvs = TrainValidationSplit(
            estimator=lr_pipeline,
            estimatorParamMaps=lr_param_grid,
            evaluator=tvs_evaluator,
            trainRatio=val_train_ratio,
            parallelism=parallelism,
            seed=seed,
        )
        lr_tvs_model = lr_tvs.fit(train_cached)
        best_lr_pipeline: PipelineModel = lr_tvs_model.bestModel
        lr_train_seconds = round(time.perf_counter() - t_lr, 2)

        lr_trials = extract_tvs_trials(lr_tvs_model, lr_param_grid, selection_metric)
        logger.info(
            "LogisticRegression zakończony w %.2f s. Najlepsza konfiguracja walidacyjna: %s",
            lr_train_seconds,
            lr_trials[0],
        )

        # Ewaluacja na zbiorze testowym
        lr_preds = best_lr_pipeline.transform(test_df)
        lr_test_metrics = evaluate_binary_predictions(lr_preds)
        logger.info(
            "LogisticRegression TEST: ROC-AUC=%.4f, PR-AUC=%.4f, F1=%.4f, Prec=%.4f, Rec=%.4f",
            lr_test_metrics["roc_auc"],
            lr_test_metrics["pr_auc"],
            lr_test_metrics["f1_score"],
            lr_test_metrics["precision"],
            lr_test_metrics["recall"],
        )

        # Współczynniki najlepszego modelu LR (cechy ustandaryzowane -> porównywalna skala)
        feature_names_lr = extract_feature_names_from_predictions(lr_preds, "raw_features")
        lr_stage_model = best_lr_pipeline.stages[-1]
        lr_coefs = sorted(
            [
                {"feature": name, "coefficient": round(float(val), 6)}
                for name, val in zip(feature_names_lr, lr_stage_model.coefficients.toArray())
            ],
            key=lambda x: abs(x["coefficient"]),
            reverse=True,
        )

        # Zapis najlepszego PipelineModel LR na dysk
        best_lr_pipeline.write().overwrite().save(str(lr_model_path))
        logger.info("Zapisano najlepszy PipelineModel LR do: %s", lr_model_path)

        # =====================================================================
        # MODEL B: GBTClassifier (Gradient-Boosted Trees wewnątrz Pipeline)
        # =====================================================================
        logger.info("=== MODEL B: GBTClassifier + TrainValidationSplit ===")
        t_gbt = time.perf_counter()
        gbt_stages, gbt_feat_col = build_preprocessing_stages(
            numeric_cols=numeric_features,
            cyclical_cols=cyclical_features,
            categorical_cols=categorical_features,
            imputer_strategy=imputer_strategy,
            imputer_rel_error=imputer_rel_error,
            include_scaler=False,  # Modele drzewiaste są niezmiennicze względem skalowania
        )
        gbt_grid_cfg = cls_cfg["gbt"]
        gbt_est = GBTClassifier(
            labelCol="label",
            featuresCol=gbt_feat_col,
            weightCol="class_weight" if use_class_weights else None,
            maxBins=int(gbt_grid_cfg.get("max_bins", 32)),
            subsamplingRate=float(gbt_grid_cfg.get("subsampling_rate", 0.8)),
            cacheNodeIds=True,
            seed=seed,
        )
        gbt_pipeline = Pipeline(stages=gbt_stages + [gbt_est])

        gbt_param_grid = (
            ParamGridBuilder()
            .addGrid(gbt_est.maxIter, [int(x) for x in gbt_grid_cfg["max_iter"]])
            .addGrid(gbt_est.maxDepth, [int(x) for x in gbt_grid_cfg["max_depth"]])
            .addGrid(gbt_est.stepSize, [float(x) for x in gbt_grid_cfg["step_size"]])
            .build()
        )
        logger.info("Liczba konfiguracji GBTClassifier w siatce: %d", len(gbt_param_grid))

        gbt_tvs = TrainValidationSplit(
            estimator=gbt_pipeline,
            estimatorParamMaps=gbt_param_grid,
            evaluator=tvs_evaluator,
            trainRatio=val_train_ratio,
            parallelism=1,  # Bezpieczne zarządzanie pamięcią 8g przy równoległej budowie drzew
            seed=seed,
        )
        gbt_tvs_model = gbt_tvs.fit(train_cached)
        best_gbt_pipeline: PipelineModel = gbt_tvs_model.bestModel
        gbt_train_seconds = round(time.perf_counter() - t_gbt, 2)

        gbt_trials = extract_tvs_trials(gbt_tvs_model, gbt_param_grid, selection_metric)
        logger.info(
            "GBTClassifier zakończony w %.2f s. Najlepsza konfiguracja walidacyjna: %s",
            gbt_train_seconds,
            gbt_trials[0],
        )

        # Ewaluacja na zbiorze testowym
        gbt_preds = best_gbt_pipeline.transform(test_df)
        gbt_test_metrics = evaluate_binary_predictions(gbt_preds)
        logger.info(
            "GBTClassifier TEST: ROC-AUC=%.4f, PR-AUC=%.4f, F1=%.4f, Prec=%.4f, Rec=%.4f",
            gbt_test_metrics["roc_auc"],
            gbt_test_metrics["pr_auc"],
            gbt_test_metrics["f1_score"],
            gbt_test_metrics["precision"],
            gbt_test_metrics["recall"],
        )

        # Ważność cech (Feature Importances) najlepszego GBTClassifier
        feature_names_gbt = extract_feature_names_from_predictions(gbt_preds, "raw_features")
        gbt_stage_model = best_gbt_pipeline.stages[-1]
        gbt_importances = sorted(
            [
                {"feature": name, "importance": round(float(val), 6)}
                for name, val in zip(
                    feature_names_gbt, gbt_stage_model.featureImportances.toArray()
                )
            ],
            key=lambda x: x["importance"],
            reverse=True,
        )

        # Zapis najlepszego PipelineModel GBT na dysk
        best_gbt_pipeline.write().overwrite().save(str(tree_model_path))
        logger.info("Zapisano najlepszy PipelineModel GBT do: %s", tree_model_path)

        # =====================================================================
        # Weryfikacja ponownego wczytania zapisanych modeli z dysku (DoD)
        # =====================================================================
        logger.info("Weryfikacja ponownego odczytu zapisanych PipelineModel z dysku...")
        reloaded_lr = PipelineModel.load(str(lr_model_path))
        reloaded_gbt = PipelineModel.load(str(tree_model_path))
        sample_test = test_df.limit(5)
        lr_reload_ok = reloaded_lr.transform(sample_test).count() == 5
        gbt_reload_ok = reloaded_gbt.transform(sample_test).count() == 5
        if not (lr_reload_ok and gbt_reload_ok):
            raise AssertionError("Błąd weryfikacji ponownego wczytania modeli z dysku!")
        logger.info("Ponowne wczytanie obu modeli z dysku zweryfikowane pomyślnie.")

        # =====================================================================
        # Zapis metryk (JSON + CSV) oraz wykresów porównawczych
        # =====================================================================
        winner = (
            "GBTClassifier"
            if gbt_test_metrics["pr_auc"] >= lr_test_metrics["pr_auc"]
            else "LogisticRegression"
        )
        total_elapsed = round(time.perf_counter() - t_total_start, 2)

        fig_comparison = figures_dir / "06_problem1_model_comparison.png"
        fig_importance = figures_dir / "07_problem1_feature_importance.png"
        plot_model_comparison(lr_test_metrics, gbt_test_metrics, output_path=fig_comparison)
        plot_feature_importances(lr_coefs, gbt_importances, output_path=fig_importance)

        # Czytelna tabela CSV porównania modeli
        comparison_csv = reports_dir / "problem1_model_comparison.csv"
        comp_rows = []
        for name, m, t_sec, best_cfg in [
            ("LogisticRegression", lr_test_metrics, lr_train_seconds, lr_trials[0]["params"]),
            ("GBTClassifier", gbt_test_metrics, gbt_train_seconds, gbt_trials[0]["params"]),
        ]:
            comp_rows.append(
                {
                    "model": name,
                    "roc_auc": m["roc_auc"],
                    "pr_auc": m["pr_auc"],
                    "f1_score": m["f1_score"],
                    "precision": m["precision"],
                    "recall": m["recall"],
                    "accuracy": m["accuracy"],
                    "balanced_accuracy": m["balanced_accuracy"],
                    "tn": m["confusion_matrix"]["tn"],
                    "fp": m["confusion_matrix"]["fp"],
                    "fn": m["confusion_matrix"]["fn"],
                    "tp": m["confusion_matrix"]["tp"],
                    "tuning_time_s": t_sec,
                    "best_params": json.dumps(best_cfg, ensure_ascii=False),
                }
            )
        pd.DataFrame(comp_rows).to_csv(comparison_csv, index=False)

        report: dict[str, Any] = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "problem": "Problem 1: Klasyfikacja binarna wystąpienia opadu deszczu (is_rain)",
            "random_seed": seed,
            "sample_fraction": args.sample_fraction,
            "execution_time_seconds": total_elapsed,
            "data_split": {
                "strategy": "temporal",
                "train_condition": f"year <= {train_end_year}",
                "test_condition": f"year > {train_end_year}",
                "train_rows": n_train,
                "test_rows": n_test,
                "validation_method": f"TrainValidationSplit(trainRatio={val_train_ratio})",
                "selection_metric": selection_metric,
            },
            "leakage_prevention": {
                "excluded_columns": leakage_present,
                "pipeline_fit_scope": "Wyłącznie zbiór treningowy (Imputer, StringIndexer, OneHotEncoder, StandardScaler, model)",
                "class_weights_scope": "Wyłącznie zbiór treningowy",
            },
            "features": {
                "numeric_features": numeric_features,
                "cyclical_features": cyclical_features,
                "categorical_features": categorical_features,
                "assembled_feature_count": len(feature_names_lr),
            },
            "class_weights_train": weight_info,
            "models": {
                "logistic_regression": {
                    "model_path": str(lr_model_path),
                    "reload_verified": lr_reload_ok,
                    "tuning_time_seconds": lr_train_seconds,
                    "num_configs_tested": len(lr_trials),
                    "best_params": lr_trials[0]["params"],
                    "best_val_score": lr_trials[0][f"val_{selection_metric}"],
                    "all_configs": lr_trials,
                    "test_metrics": lr_test_metrics,
                    "top_coefficients": lr_coefs[:15],
                },
                "gbt_classifier": {
                    "model_path": str(tree_model_path),
                    "reload_verified": gbt_reload_ok,
                    "tuning_time_seconds": gbt_train_seconds,
                    "num_configs_tested": len(gbt_trials),
                    "best_params": gbt_trials[0]["params"],
                    "best_val_score": gbt_trials[0][f"val_{selection_metric}"],
                    "all_configs": gbt_trials,
                    "test_metrics": gbt_test_metrics,
                    "top_feature_importances": gbt_importances[:15],
                },
            },
            "winner_by_pr_auc": winner,
            "artifacts": {
                "comparison_csv": str(comparison_csv),
                "comparison_figure": str(fig_comparison),
                "feature_importance_figure": str(fig_importance),
            },
        }

        with metrics_json_path.open("w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, ensure_ascii=False)

        logger.info(
            "Problem 1 zakończony pomyślnie w %.2f s! Zwycięzca wg PR-AUC: %s",
            total_elapsed,
            winner,
        )
        logger.info("Raport metryk zapisany w: %s", metrics_json_path)

    finally:
        if train_cached is not None:
            train_cached.unpersist(blocking=True)
            logger.info("Zwolniono cache zbioru treningowego (train_cached.unpersist()).")
        spark.stop()
        logger.info("Sesja SparkSession została poprawnie zamknięta.")


if __name__ == "__main__":
    main()
