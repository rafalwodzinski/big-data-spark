"""Skrypt Etapu 03: Rozproszona analiza eksploracyjna (EDA) i generacja wykresów."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pyspark import StorageLevel  # noqa: E402
from pyspark.sql import DataFrame  # noqa: E402

from src.gsod.eda import (  # noqa: E402
    compute_class_balance_and_frshtt,
    compute_correlations,
    compute_descriptive_statistics,
    compute_distributed_histograms,
    compute_temporal_aggregations,
)
from src.gsod.spark_session import create_spark_session, load_config, resolve_path  # noqa: E402
from src.gsod.visualization import (  # noqa: E402
    plot_class_balance_and_frshtt,
    plot_correlation_heatmap,
    plot_feature_distributions,
    plot_seasonality_and_trends,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("03_eda_statistics")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rozproszona analiza eksploracyjna (EDA) na oczyszczonym zbiorze GSOD."
    )
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument(
        "--plots-only",
        action="store_true",
        help="Regeneruje wyłącznie wykresy z istniejących plików reports/eda_*.csv.",
    )
    return parser.parse_args()


def _generate_all_eda_plots(
    figures_dir: Path,
    pearson_pdf: pd.DataFrame,
    spearman_pdf: pd.DataFrame,
    hist_pdf: pd.DataFrame,
    stats_pdf: pd.DataFrame,
    class_balance_pdf: pd.DataFrame,
    frshtt_pdf: pd.DataFrame,
    monthly_pdf: pd.DataFrame,
    yearly_pdf: pd.DataFrame,
    target_col: str,
    balance_info: dict,
    corr_rows: int,
    train_end_year: int,
) -> list[str]:
    paths = [
        figures_dir / "01_correlation_heatmap_pearson.png",
        figures_dir / "02_correlation_heatmap_spearman.png",
        figures_dir / "03_feature_distributions.png",
        figures_dir / "04_class_balance_and_frshtt.png",
        figures_dir / "05_seasonality_and_yearly_trends.png",
    ]
    plot_correlation_heatmap(
        pearson_pdf, f"Macierz korelacji Pearsona (N = {corr_rows:,} kompletnych obserwacji)", paths[0]
    )
    plot_correlation_heatmap(
        spearman_pdf,
        f"Macierz korelacji rang Spearmana (N = {corr_rows:,} kompletnych obserwacji)",
        paths[1],
    )
    plot_feature_distributions(hist_pdf, stats_pdf, paths[2])
    plot_class_balance_and_frshtt(class_balance_pdf, frshtt_pdf, target_col, balance_info, paths[3])
    plot_seasonality_and_trends(monthly_pdf, yearly_pdf, train_end_year, paths[4])
    return [str(p) for p in paths]


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    paths_cfg = cfg["paths"]
    eda_cfg = cfg.get("eda", {})
    split_cfg = cfg.get("split", {})

    input_path = resolve_path(paths_cfg["clean_parquet"])
    reports_dir = resolve_path(paths_cfg["reports_dir"])
    figures_dir = resolve_path(paths_cfg["figures_dir"])
    eda_summary_path = resolve_path(paths_cfg.get("eda_summary_json", "reports/eda_summary.json"))

    target_col = str(eda_cfg.get("target_column", "is_rain"))
    train_end_year = int(split_cfg.get("train_end_year", 2015))

    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    if args.plots_only:
        logger.info("Tryb --plots-only: regeneracja wykresów z %s...", reports_dir)
        with eda_summary_path.open("r", encoding="utf-8") as fh:
            prev_summary = json.load(fh)
        _generate_all_eda_plots(
            figures_dir=figures_dir,
            pearson_pdf=pd.read_csv(reports_dir / "eda_corr_pearson.csv", index_col=0),
            spearman_pdf=pd.read_csv(reports_dir / "eda_corr_spearman.csv", index_col=0),
            hist_pdf=pd.read_csv(reports_dir / "eda_histograms.csv"),
            stats_pdf=pd.read_csv(reports_dir / "eda_descriptive_stats.csv"),
            class_balance_pdf=pd.read_csv(reports_dir / "eda_class_balance.csv"),
            frshtt_pdf=pd.read_csv(reports_dir / "eda_frshtt_frequencies.csv"),
            monthly_pdf=pd.read_csv(reports_dir / "eda_monthly_seasonality.csv"),
            yearly_pdf=pd.read_csv(reports_dir / "eda_yearly_trends.csv"),
            target_col=target_col,
            balance_info=prev_summary["class_balance"],
            corr_rows=int(prev_summary["correlation_complete_rows"]),
            train_end_year=train_end_year,
        )
        logger.info("Zregenerowano wszystkie 5 wykresów EDA w %s.", figures_dir)
        return

    if not input_path.exists():
        raise FileNotFoundError(f"Nie znaleziono oczyszczonego zbioru Parquet: {input_path}")

    t_start = time.perf_counter()
    spark = create_spark_session(config=cfg, app_name="GSOD_03_EDA_Statistics")

    df: DataFrame | None = None
    try:
        df = spark.read.parquet(str(input_path)).persist(StorageLevel.MEMORY_AND_DISK)
        total_rows = df.count()
        logger.info("Utrwalono zbiór w MEMORY_AND_DISK: %d rekordów.", total_rows)

        stats_pdf = compute_descriptive_statistics(
            df,
            numeric_cols=list(eda_cfg.get("numeric_columns", [])),
            total_rows=total_rows,
            rel_error=float(eda_cfg.get("quantile_relative_error", 0.001)),
        )
        class_balance_pdf, frshtt_pdf, balance_info = compute_class_balance_and_frshtt(
            df, target_col=target_col, train_end_year=train_end_year, total_rows=total_rows
        )
        pearson_pdf, spearman_pdf, strong_corr_pdf, corr_rows = compute_correlations(
            df,
            corr_cols=list(eda_cfg.get("correlation_columns", [])),
            high_corr_threshold=float(eda_cfg.get("high_correlation_threshold", 0.70)),
        )
        hist_pdf = compute_distributed_histograms(
            df,
            hist_cols=list(eda_cfg.get("histogram_columns", [])),
            stats_pdf=stats_pdf,
            num_bins=int(eda_cfg.get("histogram_bins", 40)),
        )
        monthly_pdf, yearly_pdf = compute_temporal_aggregations(df, target_col=target_col)

        csv_outputs = {
            "eda_descriptive_stats.csv": (stats_pdf, False),
            "eda_class_balance.csv": (class_balance_pdf, False),
            "eda_frshtt_frequencies.csv": (frshtt_pdf, False),
            "eda_corr_pearson.csv": (pearson_pdf, True),
            "eda_corr_spearman.csv": (spearman_pdf, True),
            "eda_strong_correlations.csv": (strong_corr_pdf, False),
            "eda_histograms.csv": (hist_pdf, False),
            "eda_monthly_seasonality.csv": (monthly_pdf, False),
            "eda_yearly_trends.csv": (yearly_pdf, False),
        }
        csv_paths = []
        for fname, (pdf, keep_index) in csv_outputs.items():
            out = reports_dir / fname
            pdf.to_csv(out, index=keep_index)
            csv_paths.append(str(out))

        fig_paths = _generate_all_eda_plots(
            figures_dir=figures_dir,
            pearson_pdf=pearson_pdf,
            spearman_pdf=spearman_pdf,
            hist_pdf=hist_pdf,
            stats_pdf=stats_pdf,
            class_balance_pdf=class_balance_pdf,
            frshtt_pdf=frshtt_pdf,
            monthly_pdf=monthly_pdf,
            yearly_pdf=yearly_pdf,
            target_col=target_col,
            balance_info=balance_info,
            corr_rows=corr_rows,
            train_end_year=train_end_year,
        )

        target_corr_p = pearson_pdf[target_col].drop(labels=[target_col]).sort_values(key=abs, ascending=False)
        target_corr_s = spearman_pdf[target_col].drop(labels=[target_col]).sort_values(key=abs, ascending=False)

        elapsed = round(time.perf_counter() - t_start, 2)
        summary = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "input_path": str(input_path),
            "execution_time_seconds": elapsed,
            "total_rows": total_rows,
            "correlation_complete_rows": corr_rows,
            "correlation_complete_pct": round(corr_rows / total_rows * 100.0, 4) if total_rows > 0 else 0.0,
            "high_correlation_threshold": float(eda_cfg.get("high_correlation_threshold", 0.70)),
            "strong_correlations": strong_corr_pdf.to_dict(orient="records"),
            "target_correlations_pearson": {k: round(float(v), 4) for k, v in target_corr_p.items()},
            "target_correlations_spearman": {k: round(float(v), 4) for k, v in target_corr_s.items()},
            "class_balance": balance_info,
            "generated_csv_reports": csv_paths,
            "generated_figures": fig_paths,
        }
        with eda_summary_path.open("w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2, ensure_ascii=False)
        logger.info("Etap 03 (EDA) zakończony pomyślnie w %.2f s.", elapsed)
    finally:
        if df is not None:
            df.unpersist(blocking=True)
        spark.stop()
        logger.info("Sesja SparkSession została poprawnie zamknięta.")


if __name__ == "__main__":
    main()
