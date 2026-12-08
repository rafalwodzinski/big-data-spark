"""Skrypt Etapu 05 (Problem 2): Grupowanie stref klimatycznych stacji (KMeans vs BisectingKMeans)."""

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

from pyspark.ml import PipelineModel  # noqa: E402
from pyspark.sql import DataFrame, functions as F  # noqa: E402

from src.gsod.features import aggregate_station_profiles  # noqa: E402
from src.gsod.modeling import compute_cluster_profiles, run_clustering_grid_search  # noqa: E402
from src.gsod.spark_session import create_spark_session, load_config, resolve_path  # noqa: E402
from src.gsod.visualization import (  # noqa: E402
    plot_climate_world_map,
    plot_cluster_profiles_heatmap,
    plot_elbow_and_silhouette,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("05_problem2_clustering")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Problem 2 (Wariant A): Grupowanie stref klimatycznych stacji w PySpark ML."
    )
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    seed = int(cfg["project"]["random_seed"])
    paths_cfg = cfg["paths"]
    clu_cfg = cfg["ml"]["clustering"]

    input_path = resolve_path(paths_cfg["clean_parquet"])
    profiles_parquet = resolve_path(paths_cfg["station_profiles_parquet"])
    kmeans_model_path = resolve_path(paths_cfg["problem2_kmeans_model"])
    bisecting_model_path = resolve_path(paths_cfg["problem2_bisecting_model"])
    metrics_json_path = resolve_path(paths_cfg["problem2_metrics_json"])
    reports_dir = resolve_path(paths_cfg["reports_dir"])
    figures_dir = resolve_path(paths_cfg["figures_dir"])

    min_days = int(clu_cfg.get("min_station_days", 365))
    min_months = int(clu_cfg.get("min_active_months", 10))
    feature_cols = list(clu_cfg["feature_columns"])
    k_values = [int(k) for k in clu_cfg.get("k_values", [3, 4, 5, 6, 7, 8])]

    if not input_path.exists():
        raise FileNotFoundError(f"Nie znaleziono oczyszczonego zbioru Parquet: {input_path}")

    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    kmeans_model_path.parent.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    spark = create_spark_session(config=cfg, app_name="GSOD_05_Problem2_Clustering")
    stations_df: DataFrame | None = None

    try:
        df_clean = spark.read.parquet(str(input_path))
        stations_raw, total_stations, kept_stations = aggregate_station_profiles(
            df_clean, min_station_days=min_days, min_active_months=min_months
        )
        stations_df = stations_raw.cache()
        stations_df.count()
        stations_df.coalesce(1).write.mode("overwrite").parquet(str(profiles_parquet))

        grid_results, best_kmeans, best_bisecting = run_clustering_grid_search(
            stations_df, clu_cfg, seed=seed
        )

        best_kmeans["model"].write().overwrite().save(str(kmeans_model_path))
        best_bisecting["model"].write().overwrite().save(str(bisecting_model_path))

        sample_5 = stations_df.limit(5)
        km_reload_ok = PipelineModel.load(str(kmeans_model_path)).transform(sample_5).count() == 5
        bkm_reload_ok = PipelineModel.load(str(bisecting_model_path)).transform(sample_5).count() == 5
        if not (km_reload_ok and bkm_reload_ok):
            raise AssertionError("Błąd weryfikacji ponownego wczytania modeli Problem 2!")

        winner_algo = (
            "KMeans"
            if best_kmeans["silhouette"] >= best_bisecting["silhouette"]
            else "BisectingKMeans"
        )
        winner_bundle = best_kmeans if winner_algo == "KMeans" else best_bisecting

        km_profiles_pdf = compute_cluster_profiles(best_kmeans["preds"], feature_cols)
        bkm_profiles_pdf = compute_cluster_profiles(best_bisecting["preds"], feature_cols)
        winner_profiles_pdf = km_profiles_pdf if winner_algo == "KMeans" else bkm_profiles_pdf

        stations_geo_pdf = (
            winner_bundle["preds"]
            .filter(F.col("LAT").isNotNull() & F.col("LON").isNotNull())
            .select("LAT", "LON", "prediction")
            .toPandas()
        )

        grid_pdf = pd.DataFrame(grid_results)
        grid_csv = reports_dir / "problem2_grid_comparison.csv"
        profiles_csv = reports_dir / "problem2_cluster_profiles.csv"
        grid_pdf.drop(columns=["cluster_sizes"]).to_csv(grid_csv, index=False)
        winner_profiles_pdf.to_csv(profiles_csv, index=False)

        fig_elbow = figures_dir / "08_problem2_elbow_silhouette.pdf"
        fig_profiles = figures_dir / "09_problem2_cluster_profiles.pdf"
        fig_map = figures_dir / "10_problem2_climate_world_map.pdf"

        plot_elbow_and_silhouette(grid_pdf, fig_elbow)
        plot_cluster_profiles_heatmap(
            winner_profiles_pdf, feature_cols, winner_algo, int(winner_bundle["k"]), fig_profiles
        )
        plot_climate_world_map(
            stations_geo_pdf, winner_profiles_pdf, winner_algo, int(winner_bundle["k"]), fig_map
        )

        elapsed = round(time.perf_counter() - t_start, 2)
        report: dict[str, Any] = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "problem": "Problem 2 (Wariant A): Grupowanie stref klimatycznych stacji pogodowych",
            "random_seed": seed,
            "execution_time_seconds": elapsed,
            "station_aggregation": {
                "input_clean_parquet": str(input_path),
                "output_profiles_parquet": str(profiles_parquet),
                "min_station_days": min_days,
                "min_active_months": min_months,
                "total_unique_stations": total_stations,
                "stations_retained_for_clustering": kept_stations,
                "retained_pct": round(kept_stations / total_stations * 100.0, 2)
                if total_stations > 0
                else 0.0,
                "cached_in_spark": True,
            },
            "preprocessing_pipeline": {
                "stages": [
                    "Imputer(median)",
                    "VectorAssembler",
                    "StandardScaler(withMean=False, withStd=True)",
                ],
                "feature_columns": feature_cols,
                "geo_coords_excluded_from_features": ["LAT", "LON"],
                "geo_coords_role": "Niezależna walidacja geograficzna na mapie świata",
            },
            "k_values_tested": k_values,
            "all_configurations": grid_results,
            "best_models": {
                "kmeans": {
                    "model_path": str(kmeans_model_path),
                    "reload_verified": km_reload_ok,
                    "best_k": int(best_kmeans["k"]),
                    "best_silhouette": round(float(best_kmeans["silhouette"]), 6),
                    "training_cost": round(float(best_kmeans["training_cost"]), 2),
                    "cluster_profiles": km_profiles_pdf.to_dict(orient="records"),
                },
                "bisecting_kmeans": {
                    "model_path": str(bisecting_model_path),
                    "reload_verified": bkm_reload_ok,
                    "best_k": int(best_bisecting["k"]),
                    "best_silhouette": round(float(best_bisecting["silhouette"]), 6),
                    "training_cost": round(float(best_bisecting["training_cost"]), 2),
                    "cluster_profiles": bkm_profiles_pdf.to_dict(orient="records"),
                },
            },
            "winner_by_silhouette": {
                "algorithm": winner_algo,
                "best_k": int(winner_bundle["k"]),
                "silhouette_score": round(float(winner_bundle["silhouette"]), 6),
                "training_cost": round(float(winner_bundle["training_cost"]), 2),
            },
            "artifacts": {
                "grid_comparison_csv": str(grid_csv),
                "cluster_profiles_csv": str(profiles_csv),
                "elbow_silhouette_figure": str(fig_elbow),
                "cluster_profiles_figure": str(fig_profiles),
                "world_map_figure": str(fig_map),
            },
        }
        with metrics_json_path.open("w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, ensure_ascii=False)

        logger.info(
            "Etap 05 zakończony pomyślnie w %.2f s. Zwycięzca: %s (k=%d, sil=%.4f)",
            elapsed,
            winner_algo,
            int(winner_bundle["k"]),
            float(winner_bundle["silhouette"]),
        )
    finally:
        if stations_df is not None:
            stations_df.unpersist(blocking=True)
        spark.stop()
        logger.info("Sesja SparkSession została poprawnie zamknięta.")


if __name__ == "__main__":
    main()
