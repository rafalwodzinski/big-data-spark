"""Skrypt Etapu 06: Weryfikacja zapisanych modeli bez ponownego treningu i wykresy 300 DPI."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pyspark import StorageLevel  # noqa: E402
from pyspark.ml import PipelineModel  # noqa: E402
from pyspark.ml.evaluation import ClusteringEvaluator  # noqa: E402
from pyspark.sql import DataFrame, functions as F  # noqa: E402

from src.gsod.evaluation import (  # noqa: E402
    compute_roc_pr_curve_points,
    evaluate_binary_predictions,
    verify_metric_match,
)
from src.gsod.features import add_stateless_domain_features  # noqa: E402
from src.gsod.spark_session import create_spark_session, load_config, resolve_path  # noqa: E402
from src.gsod.visualization import (  # noqa: E402
    plot_climate_world_map,
    plot_cluster_profiles_heatmap,
    plot_elbow_and_silhouette,
    plot_feature_importances,
    plot_hyperparameter_tuning,
    plot_model_comparison,
    plot_roc_and_pr_curves,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("06_evaluate_and_visualize")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Weryfikacja zapisanych modeli (bez ponownego treningu) i generacja wykresów."
    )
    parser.add_argument("--config", type=str, default="configs/config.yaml")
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
        # 1. Weryfikacja Problemu 1 (inferencja z zapisanych modeli na zbiorze testowym)
        logger.info("=== CZĘŚĆ 1: Wczytywanie i inferencja modeli Problemu 1 ===")
        t_p1 = time.perf_counter()
        reloaded_lr = PipelineModel.load(str(p1_lr_path))
        reloaded_gbt = PipelineModel.load(str(p1_tree_path))

        df_clean = spark.read.parquet(str(clean_parquet))
        leakage_cols = [c for c in cls_cfg["excluded_leakage_columns"] if c in df_clean.columns]
        df_feat = add_stateless_domain_features(
            df_clean.drop(*leakage_cols), target_col=str(cls_cfg["target_column"])
        )
        model_cols = (
            ["label"]
            + list(cls_cfg["numeric_features"])
            + list(cls_cfg["cyclical_features"])
            + list(cls_cfg["categorical_features"])
        )
        test_df = (
            df_feat.filter(F.col("year") > F.lit(int(split_cfg["train_end_year"])))
            .select(*model_cols)
            .filter(F.col("label").isNotNull())
            .persist(StorageLevel.MEMORY_AND_DISK)
        )
        n_test = test_df.count()
        logger.info("Zbiór testowy Problemu 1 utrwalony: %d rekordów.", n_test)

        lr_preds = reloaded_lr.transform(test_df)
        lr_reproduced = evaluate_binary_predictions(lr_preds)
        lr_curve = compute_roc_pr_curve_points(lr_preds, num_bins=100)

        gbt_preds = reloaded_gbt.transform(test_df)
        gbt_reproduced = evaluate_binary_predictions(gbt_preds)
        gbt_curve = compute_roc_pr_curve_points(gbt_preds, num_bins=100)
        p1_infer_sec = round(time.perf_counter() - t_p1, 2)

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

        test_df.unpersist(blocking=True)
        test_df = None

        # 2. Weryfikacja Problemu 2 (inferencja na profilach stacji)
        logger.info("=== CZĘŚĆ 2: Wczytywanie i inferencja modeli Problemu 2 ===")
        t_p2 = time.perf_counter()
        reloaded_km = PipelineModel.load(str(p2_km_path))
        reloaded_bkm = PipelineModel.load(str(p2_bkm_path))

        stations_df = spark.read.parquet(str(profiles_parquet)).cache()
        n_stations = stations_df.count()

        clu_eval = ClusteringEvaluator(
            predictionCol="prediction",
            featuresCol="features",
            metricName="silhouette",
            distanceMeasure="squaredEuclidean",
        )
        km_preds = reloaded_km.transform(stations_df)
        km_sil_repr = float(clu_eval.evaluate(km_preds))
        km_sizes_repr = sorted(int(r["count"]) for r in km_preds.groupBy("prediction").count().collect())

        bkm_preds = reloaded_bkm.transform(stations_df)
        bkm_sil_repr = float(clu_eval.evaluate(bkm_preds))
        bkm_sizes_repr = sorted(int(r["count"]) for r in bkm_preds.groupBy("prediction").count().collect())
        p2_infer_sec = round(time.perf_counter() - t_p2, 2)

        saved_km = p2_report["best_models"]["kmeans"]
        saved_bkm = p2_report["best_models"]["bisecting_kmeans"]
        km_sil_diff = abs(float(saved_km["best_silhouette"]) - km_sil_repr)
        bkm_sil_diff = abs(float(saved_bkm["best_silhouette"]) - bkm_sil_repr)
        km_sizes_saved = sorted(int(p["station_count"]) for p in saved_km["cluster_profiles"])
        bkm_sizes_saved = sorted(int(p["station_count"]) for p in saved_bkm["cluster_profiles"])
        km_ok = (km_sil_diff <= 1e-4) and (km_sizes_saved == km_sizes_repr)
        bkm_ok = (bkm_sil_diff <= 1e-4) and (bkm_sizes_saved == bkm_sizes_repr)

        winner_algo = p2_report["winner_by_silhouette"]["algorithm"]
        winner_k = int(p2_report["winner_by_silhouette"]["best_k"])
        winner_preds = km_preds if winner_algo == "KMeans" else bkm_preds
        stations_geo_pdf = (
            winner_preds.filter(F.col("LAT").isNotNull() & F.col("LON").isNotNull())
            .select("LAT", "LON", "prediction")
            .toPandas()
        )

        # 3. Generacja kompletu wykresów wektorowych PDF (300 DPI dla warstw rastrowych)
        fig_p1_comp = figures_dir / "06_problem1_model_comparison.pdf"
        fig_p1_imp = figures_dir / "07_problem1_feature_importance.pdf"
        fig_p1_tune = figures_dir / "11_problem1_hyperparameter_tuning.pdf"
        fig_p1_roc_pr = figures_dir / "12_problem1_roc_pr_curves.pdf"
        fig_p2_elbow = figures_dir / "08_problem2_elbow_silhouette.pdf"
        fig_p2_prof = figures_dir / "09_problem2_cluster_profiles.pdf"
        fig_p2_map = figures_dir / "10_problem2_climate_world_map.pdf"

        plot_model_comparison(lr_reproduced, gbt_reproduced, fig_p1_comp)
        plot_feature_importances(
            p1_report["models"]["logistic_regression"]["top_coefficients"],
            p1_report["models"]["gbt_classifier"]["top_feature_importances"],
            fig_p1_imp,
        )
        plot_hyperparameter_tuning(p1_report, fig_p1_tune)

        cm_gbt = gbt_reproduced["confusion_matrix"]
        pos_baseline = (cm_gbt["tp"] + cm_gbt["fn"]) / float(cm_gbt["total"])
        plot_roc_and_pr_curves(
            lr_curve, gbt_curve, lr_reproduced, gbt_reproduced, pos_baseline, fig_p1_roc_pr
        )

        grid_pdf = pd.DataFrame(p2_report["all_configurations"])
        winner_key = "kmeans" if winner_algo == "KMeans" else "bisecting_kmeans"
        winner_profiles_pdf = pd.DataFrame(p2_report["best_models"][winner_key]["cluster_profiles"])
        feature_cols = list(clu_cfg["feature_columns"])

        plot_elbow_and_silhouette(grid_pdf, fig_p2_elbow)
        plot_cluster_profiles_heatmap(
            winner_profiles_pdf, feature_cols, winner_algo, winner_k, fig_p2_prof
        )
        plot_climate_world_map(
            stations_geo_pdf, winner_profiles_pdf, winner_algo, winner_k, fig_p2_map
        )

        # 4. Zapis protokołu weryfikacji JSON + asercja DoD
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
                "inference_time_seconds": p1_infer_sec,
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
                "inference_time_seconds": p2_infer_sec,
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

        if not all_passed:
            raise AssertionError("Błąd weryfikacji reprodukowalności!")

        logger.info(
            "Etap 06 zakończony w %.2f s — wszystkie 4 zapisane modele odtworzyły 100%% identyczne metryki!",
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
