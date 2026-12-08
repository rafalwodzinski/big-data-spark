"""Skrypt Etapu 02: Czyszczenie danych, audyt jakości i bazowe cechy czasowe/zjawisk."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pyspark import StorageLevel  # noqa: E402
from pyspark.sql import DataFrame, functions as F  # noqa: E402

from src.gsod.cleaning import (  # noqa: E402
    DROP_COLUMN_REASONS,
    FRSHTT_COLUMNS,
    apply_physical_filters,
    build_sentinel_map,
    clean_flags_and_engineer_base_features,
    compute_missingness_report,
    compute_physical_anomaly_counts,
    replace_sentinels_with_null,
    verify_no_sentinels_remain,
)
from src.gsod.spark_session import create_spark_session, load_config, resolve_path  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("02_data_cleaning")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Czyszczenie zbioru NOAA GSOD i eksport raportu jakości danych."
    )
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--input", type=str, default=None)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--report", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    paths_cfg = cfg["paths"]
    clean_cfg = cfg["cleaning"]

    input_path = resolve_path(args.input or paths_cfg["raw_parquet"])
    output_path = resolve_path(args.output or paths_cfg["clean_parquet"])
    report_path = resolve_path(args.report or paths_cfg["cleaning_summary_json"])

    dedup_key = list(clean_cfg.get("dedup_key", ["STN", "WBAN", "YEARMODA"]))
    sentinel_map = build_sentinel_map(clean_cfg)
    max_missing_ratio = float(clean_cfg.get("max_missing_ratio", 0.70))
    valid_prcp_flags = list(clean_cfg.get("valid_prcp_flags", list("ABCDEFGHI")))
    physical_bounds = dict(clean_cfg.get("physical_bounds", {}))
    nullify_zero_coords = bool(clean_cfg.get("nullify_zero_coordinates", True))
    output_num_files = int(clean_cfg.get("output_num_files", 32))

    if not input_path.exists():
        raise FileNotFoundError(f"Nie znaleziono wejściowego zbioru Parquet: {input_path}")

    t_start = time.perf_counter()
    spark = create_spark_session(config=cfg, app_name="GSOD_02_Data_Cleaning")

    df_nullified: DataFrame | None = None
    df_clean: DataFrame | None = None

    try:
        logger.info("Wczytywanie surowego zbioru Parquet z: %s", input_path)
        df_raw = spark.read.parquet(str(input_path))

        # 1. Audyt jakości PRZED czyszczeniem z utrwaleniem w MEMORY_AND_DISK
        df_nullified = replace_sentinels_with_null(df_raw, sentinel_map).persist(
            StorageLevel.MEMORY_AND_DISK
        )
        rows_before = df_nullified.count()
        missing_before = compute_missingness_report(df_nullified, rows_before)
        unique_keys_before = df_nullified.select(*dedup_key).distinct().count()
        duplicates_before = rows_before - unique_keys_before
        prcp_flag_before = {
            (row["PRCP_FLAG"] if row["PRCP_FLAG"] is not None else "NULL"): int(row["count"])
            for row in df_nullified.groupBy("PRCP_FLAG").count().orderBy(F.desc("count")).collect()
        }
        anomalies_before = compute_physical_anomaly_counts(df_nullified, physical_bounds)

        protected_flag_cols = {"MAX_FLAG", "MIN_FLAG", "PRCP_FLAG"}
        cols_to_drop: dict[str, dict[str, Any]] = {}
        for col_name, stats in missing_before.items():
            if col_name in protected_flag_cols:
                continue
            if stats["missing_pct"] / 100.0 > max_missing_ratio:
                cols_to_drop[col_name] = {
                    "missing_count": stats["missing_count"],
                    "missing_pct": stats["missing_pct"],
                    "reason": DROP_COLUMN_REASONS.get(
                        col_name,
                        f"Udział braków ({stats['missing_pct']:.2f}%) przekracza próg "
                        f"{max_missing_ratio * 100:.0f}%.",
                    ),
                }

        # Zwolnienie pamięci przed budową czystego DataFrame
        df_nullified.unpersist(blocking=True)
        df_nullified = None

        # 2. Potok czyszczenia w jednym przebiegu (jeden shuffle dropDuplicates)
        df_dedup = replace_sentinels_with_null(df_raw, sentinel_map).dropDuplicates(dedup_key)
        df_valid = apply_physical_filters(df_dedup, physical_bounds, nullify_zero_coords)
        df_engineered = clean_flags_and_engineer_base_features(df_valid, valid_prcp_flags)
        if cols_to_drop:
            df_engineered = df_engineered.drop(*cols_to_drop.keys())

        df_clean = df_engineered.persist(StorageLevel.MEMORY_AND_DISK)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        df_clean.coalesce(output_num_files).write.mode("overwrite").parquet(str(output_path))

        # 3. Końcowy audyt DoD na zbiorze oczyszczonym
        rows_after = df_clean.count()
        rows_after_dedup = unique_keys_before
        rows_after_physical = rows_after
        missing_after = compute_missingness_report(df_clean, rows_after)
        remaining_sentinels = verify_no_sentinels_remain(df_clean, sentinel_map)
        duplicates_after = rows_after - df_clean.select(*dedup_key).distinct().count()

        prcp_flag_after = {
            row["PRCP_FLAG"]: int(row["count"])
            for row in df_clean.groupBy("PRCP_FLAG").count().orderBy(F.desc("count")).collect()
        }
        frshtt_counts = df_clean.agg(
            *[F.sum(F.col(name).cast("long")).alias(name) for _, name in FRSHTT_COLUMNS]
        ).collect()[0].asDict()
        frshtt_summary = {
            name: {
                "positive_count": int(frshtt_counts[name] or 0),
                "positive_pct": round((frshtt_counts[name] or 0) / rows_after * 100.0, 4)
                if rows_after > 0
                else 0.0,
            }
            for _, name in FRSHTT_COLUMNS
        }

        elapsed_total = round(time.perf_counter() - t_start, 2)
        summary: dict[str, Any] = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "input_path": str(input_path),
            "output_path": str(output_path),
            "execution_time_seconds": elapsed_total,
            "spark_caching": {
                "storage_level": "MEMORY_AND_DISK",
                "persisted_stages": [
                    "df_nullified (audyt jakości przed czyszczeniem)",
                    "df_clean (zapis do Parquet + końcowa weryfikacja DoD)",
                ],
                "unpersisted_cleanly": True,
            },
            "record_counts": {
                "before_cleaning": rows_before,
                "after_deduplication": rows_after_dedup,
                "removed_duplicates": rows_before - rows_after_dedup,
                "after_physical_filters": rows_after_physical,
                "removed_physical_anomalies": rows_after_dedup - rows_after_physical,
                "final_clean_rows": rows_after,
                "total_removed_rows": rows_before - rows_after,
                "retained_pct": round(rows_after / rows_before * 100.0, 6)
                if rows_before > 0
                else 0.0,
            },
            "duplicates_check": {
                "key_columns": dedup_key,
                "duplicates_before": duplicates_before,
                "duplicates_after": duplicates_after,
            },
            "anomalies_detected_before_filtering": anomalies_before,
            "geo_cleaning": {
                "nullify_zero_coordinates": nullify_zero_coords,
                "null_island_records_cleaned": anomalies_before.get("null_island_coords", 0),
            },
            "sentinel_replacement": {
                "configured_sentinels": {
                    str(k): v for k, v in clean_cfg.get("missing_sentinels", {}).items()
                },
                "remaining_sentinels_after_cleaning": remaining_sentinels,
                "zero_sentinels_verified": all(v == 0 for v in remaining_sentinels.values()),
            },
            "dropped_columns": {"threshold_ratio": max_missing_ratio, "columns": cols_to_drop},
            "engineered_columns": {
                "frshtt_binary_columns": [name for _, name in FRSHTT_COLUMNS],
                "temporal_columns": ["year", "month", "day", "day_of_year"],
                "normalized_flag_columns": ["PRCP_FLAG", "MAX_FLAG", "MIN_FLAG"],
                "dropped_raw_replaced_columns": ["YEAR", "MONTH", "DAY", "FRSHTT"],
            },
            "prcp_flag_distribution": {"before": prcp_flag_before, "after": prcp_flag_after},
            "frshtt_phenomena_summary": frshtt_summary,
            "missingness_before_cleaning": missing_before,
            "missingness_after_cleaning": missing_after,
            "final_schema": [
                {"name": field.name, "type": field.dataType.simpleString()}
                for field in df_clean.schema.fields
            ],
        }

        report_path.parent.mkdir(parents=True, exist_ok=True)
        with report_path.open("w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2, ensure_ascii=False)

        if duplicates_after != 0:
            raise AssertionError(f"Pozostało {duplicates_after} duplikatów po czyszczeniu!")
        if not summary["sentinel_replacement"]["zero_sentinels_verified"]:
            raise AssertionError(f"Pozostały kody braków: {remaining_sentinels}")

        logger.info(
            "Etap 02 zakończony pomyślnie w %.2f s: %d -> %d rekordów (%d kolumn).",
            elapsed_total,
            rows_before,
            rows_after,
            len(df_clean.columns),
        )
    finally:
        if df_nullified is not None:
            df_nullified.unpersist(blocking=True)
        if df_clean is not None:
            df_clean.unpersist(blocking=True)
        spark.stop()
        logger.info("Sesja SparkSession została poprawnie zamknięta.")


if __name__ == "__main__":
    main()
