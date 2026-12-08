"""Skrypt Etapu 01: Konwersja surowych danych NOAA GSOD do formatu kolumnowego Parquet."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.gsod.ingestion import (  # noqa: E402
    enrich_with_stations,
    load_station_metadata,
    parse_gsod_fixed_width,
)
from src.gsod.spark_session import create_spark_session, load_config, resolve_path  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("01_ingest_to_parquet")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Konwersja surowych danych NOAA GSOD do typowanego formatu Parquet."
    )
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument("--sample", action="store_true", help="Użyj sample.csv (szybki test).")
    parser.add_argument("--input", type=str, default=None, help="Nadpisanie pliku wejściowego.")
    parser.add_argument("--output", type=str, default=None, help="Nadpisanie katalogu Parquet.")
    parser.add_argument("--no-stations", action="store_true", help="Pomiń złączenie ze stacjami.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    paths_cfg = cfg["paths"]
    ingest_cfg = cfg.get("ingestion", {})

    if args.input:
        input_path = resolve_path(args.input)
    elif args.sample:
        input_path = resolve_path(paths_cfg["raw_gsod_sample_csv"])
    else:
        input_path = resolve_path(paths_cfg["raw_gsod_csv"])

    if args.output:
        output_path = resolve_path(args.output)
    elif args.sample:
        output_path = resolve_path("data/processed/gsod_sample_raw.parquet")
    else:
        output_path = resolve_path(paths_cfg["raw_parquet"])

    stations_csv = resolve_path(paths_cfg["raw_stations_csv"])
    stations_parquet = resolve_path(paths_cfg["stations_parquet"])
    join_stations = bool(ingest_cfg.get("join_station_metadata", True)) and not args.no_stations
    partition_by = list(ingest_cfg.get("partition_by", []))
    output_num_files = int(ingest_cfg.get("output_num_files", 32))

    if not input_path.exists():
        raise FileNotFoundError(f"Nie znaleziono surowego pliku GSOD: {input_path}")

    t0 = time.perf_counter()
    spark = create_spark_session(config=cfg, app_name="GSOD_01_Ingest_To_Parquet")

    try:
        logger.info("Wczytywanie surowych danych GSOD z: %s", input_path)
        df = parse_gsod_fixed_width(spark, input_path)

        if join_stations and stations_csv.exists():
            logger.info("Wczytywanie metadanych stacji z: %s", stations_csv)
            stations_df = load_station_metadata(spark, stations_csv)
            stations_df.coalesce(1).write.mode("overwrite").parquet(str(stations_parquet))
            df = enrich_with_stations(df, stations_df)

        logger.info("Zapisywanie zbioru Parquet do: %s", output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        writer_df = df.coalesce(1) if args.sample else df.coalesce(output_num_files)
        writer = writer_df.write.mode("overwrite")
        if partition_by:
            writer = writer.partitionBy(*partition_by)
        writer.parquet(str(output_path))
        logger.info("Zapis Parquet zakończony w %.2f s.", time.perf_counter() - t0)

        t_read = time.perf_counter()
        verify_df = spark.read.parquet(str(output_path))
        row_count = verify_df.count()
        logger.info("Weryfikacja odczytu: %d wierszy w %.2f s.", row_count, time.perf_counter() - t_read)
        verify_df.printSchema()
        verify_df.show(5, truncate=False)
    finally:
        spark.stop()
        logger.info("Sesja SparkSession została poprawnie zamknięta.")


if __name__ == "__main__":
    main()
