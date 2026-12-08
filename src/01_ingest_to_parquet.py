"""Etap 01: Konwersja surowych danych NOAA GSOD do formatu kolumnowego Parquet.

Wczytuje surowy plik GSOD (format stałoszerokościowy 138 znaków/wiersz zgodnie ze
specyfikacją GSOD_DESC.txt) z jawnym schematem kolumn, opcjonalnie wzbogaca rekordy
o metadane stacji pogodowych NOAA ISD (isd-history.csv) poprzez broadcast left join
i zapisuje wynik do ``data/processed/gsod_raw.parquet``.

Uwaga: Wartości zastępcze braków (np. 9999.9, 999.9, 99.99) są celowo zachowane
w ``gsod_raw.parquet``, aby na etapie czyszczenia (Etap 02) wykonać pełny audyt
jakości danych i rozkładu braków.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession, functions as F
from pyspark.sql.types import DoubleType, IntegerType, StringType, StructField, StructType

from src.spark_session import create_spark_session, load_config, resolve_path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("01_ingest_to_parquet")

# Jawny schemat dziennych obserwacji pogodowych GSOD (zgodny z GSOD_DESC.txt)
GSOD_SCHEMA = StructType(
    [
        StructField("STN", StringType(), True),
        StructField("WBAN", StringType(), True),
        StructField("YEARMODA", IntegerType(), True),
        StructField("YEAR", IntegerType(), True),
        StructField("MONTH", IntegerType(), True),
        StructField("DAY", IntegerType(), True),
        StructField("TEMP", DoubleType(), True),
        StructField("TEMP_CNT", IntegerType(), True),
        StructField("DEWP", DoubleType(), True),
        StructField("DEWP_CNT", IntegerType(), True),
        StructField("SLP", DoubleType(), True),
        StructField("SLP_CNT", IntegerType(), True),
        StructField("STP", DoubleType(), True),
        StructField("STP_CNT", IntegerType(), True),
        StructField("VISIB", DoubleType(), True),
        StructField("VISIB_CNT", IntegerType(), True),
        StructField("WDSP", DoubleType(), True),
        StructField("WDSP_CNT", IntegerType(), True),
        StructField("MXSPD", DoubleType(), True),
        StructField("GUST", DoubleType(), True),
        StructField("MAX", DoubleType(), True),
        StructField("MAX_FLAG", StringType(), True),
        StructField("MIN", DoubleType(), True),
        StructField("MIN_FLAG", StringType(), True),
        StructField("PRCP", DoubleType(), True),
        StructField("PRCP_FLAG", StringType(), True),
        StructField("SNDP", DoubleType(), True),
        StructField("FRSHTT", StringType(), True),
    ]
)

# Surowy schemat CSV dla pliku isd-history.csv (wczytywany jako napisy przed rzutowaniem)
STATIONS_RAW_SCHEMA = StructType(
    [
        StructField("USAF", StringType(), True),
        StructField("WBAN", StringType(), True),
        StructField("STATION NAME", StringType(), True),
        StructField("CTRY", StringType(), True),
        StructField("STATE", StringType(), True),
        StructField("ICAO", StringType(), True),
        StructField("LAT", StringType(), True),
        StructField("LON", StringType(), True),
        StructField("ELEV(M)", StringType(), True),
        StructField("BEGIN", StringType(), True),
        StructField("END", StringType(), True),
    ]
)

# Docelowy typowany schemat metadanych stacji pogodowych
STATIONS_SCHEMA = StructType(
    [
        StructField("USAF", StringType(), True),
        StructField("WBAN", StringType(), True),
        StructField("STATION_NAME", StringType(), True),
        StructField("CTRY", StringType(), True),
        StructField("STATE", StringType(), True),
        StructField("ICAO", StringType(), True),
        StructField("LAT", DoubleType(), True),
        StructField("LON", DoubleType(), True),
        StructField("ELEV_M", DoubleType(), True),
        StructField("BEGIN", IntegerType(), True),
        StructField("END", IntegerType(), True),
    ]
)


def _trim_or_null(col_expr) -> F.Column:
    """Usuwa skrajne spacje i zamienia puste ciągi znaków na NULL."""
    trimmed = F.trim(col_expr)
    return F.when(F.length(trimmed) > 0, trimmed).otherwise(F.lit(None))


def parse_gsod_fixed_width(spark: SparkSession, input_path: Path) -> DataFrame:
    """Parsuje stałoszerokościowy plik GSOD do typowanego DataFrame Sparka.

    Pozycje kolumn odpowiadają specyfikacji NOAA ``GSOD_DESC.txt`` (indeksowanie od 1).
    Odfiltrowywane są puste wiersze oraz powtórzone nagłówki zaczynające się od ``STN---``.
    """
    raw_lines = spark.read.text(str(input_path))

    # Pominięcie nagłówków (również powtórzonych przy łączeniu plików rocznych) i pustych linii
    data_lines = raw_lines.filter(
        (F.length(F.col("value")) >= 138)
        & (~F.col("value").startswith("STN---"))
    )

    v = F.col("value")
    parsed = data_lines.select(
        _trim_or_null(F.substring(v, 1, 6)).alias("STN"),
        _trim_or_null(F.substring(v, 8, 5)).alias("WBAN"),
        _trim_or_null(F.substring(v, 15, 8)).cast(IntegerType()).alias("YEARMODA"),
        _trim_or_null(F.substring(v, 15, 4)).cast(IntegerType()).alias("YEAR"),
        _trim_or_null(F.substring(v, 19, 2)).cast(IntegerType()).alias("MONTH"),
        _trim_or_null(F.substring(v, 21, 2)).cast(IntegerType()).alias("DAY"),
        _trim_or_null(F.substring(v, 25, 6)).cast(DoubleType()).alias("TEMP"),
        _trim_or_null(F.substring(v, 32, 2)).cast(IntegerType()).alias("TEMP_CNT"),
        _trim_or_null(F.substring(v, 36, 6)).cast(DoubleType()).alias("DEWP"),
        _trim_or_null(F.substring(v, 43, 2)).cast(IntegerType()).alias("DEWP_CNT"),
        _trim_or_null(F.substring(v, 47, 6)).cast(DoubleType()).alias("SLP"),
        _trim_or_null(F.substring(v, 54, 2)).cast(IntegerType()).alias("SLP_CNT"),
        _trim_or_null(F.substring(v, 58, 6)).cast(DoubleType()).alias("STP"),
        _trim_or_null(F.substring(v, 65, 2)).cast(IntegerType()).alias("STP_CNT"),
        _trim_or_null(F.substring(v, 69, 5)).cast(DoubleType()).alias("VISIB"),
        _trim_or_null(F.substring(v, 75, 2)).cast(IntegerType()).alias("VISIB_CNT"),
        _trim_or_null(F.substring(v, 79, 5)).cast(DoubleType()).alias("WDSP"),
        _trim_or_null(F.substring(v, 85, 2)).cast(IntegerType()).alias("WDSP_CNT"),
        _trim_or_null(F.substring(v, 89, 5)).cast(DoubleType()).alias("MXSPD"),
        _trim_or_null(F.substring(v, 96, 5)).cast(DoubleType()).alias("GUST"),
        _trim_or_null(F.substring(v, 103, 6)).cast(DoubleType()).alias("MAX"),
        _trim_or_null(F.substring(v, 109, 1)).alias("MAX_FLAG"),
        _trim_or_null(F.substring(v, 111, 6)).cast(DoubleType()).alias("MIN"),
        _trim_or_null(F.substring(v, 117, 1)).alias("MIN_FLAG"),
        _trim_or_null(F.substring(v, 119, 5)).cast(DoubleType()).alias("PRCP"),
        _trim_or_null(F.substring(v, 124, 1)).alias("PRCP_FLAG"),
        _trim_or_null(F.substring(v, 126, 5)).cast(DoubleType()).alias("SNDP"),
        _trim_or_null(F.substring(v, 133, 6)).alias("FRSHTT"),
    )

    # Wymuszenie dokładnej kolejności i typów z jawnego schematu GSOD_SCHEMA
    return parsed.select(
        [F.col(field.name).cast(field.dataType).alias(field.name) for field in GSOD_SCHEMA.fields]
    )


def load_station_metadata(spark: SparkSession, stations_path: Path) -> DataFrame:
    """Wczytuje plik metadanych stacji NOAA ISD (isd-history.csv) z jawnym schematem."""
    raw_stations = (
        spark.read.option("header", True)
        .option("quote", '"')
        .option("escape", '"')
        .schema(STATIONS_RAW_SCHEMA)
        .csv(str(stations_path))
    )

    stations = raw_stations.select(
        _trim_or_null(F.col("USAF")).alias("USAF"),
        _trim_or_null(F.col("WBAN")).alias("WBAN"),
        _trim_or_null(F.col("STATION NAME")).alias("STATION_NAME"),
        _trim_or_null(F.col("CTRY")).alias("CTRY"),
        _trim_or_null(F.col("STATE")).alias("STATE"),
        _trim_or_null(F.col("ICAO")).alias("ICAO"),
        _trim_or_null(F.col("LAT")).cast(DoubleType()).alias("LAT"),
        _trim_or_null(F.col("LON")).cast(DoubleType()).alias("LON"),
        _trim_or_null(F.col("ELEV(M)")).cast(DoubleType()).alias("ELEV_M"),
        _trim_or_null(F.col("BEGIN")).cast(IntegerType()).alias("BEGIN"),
        _trim_or_null(F.col("END")).cast(IntegerType()).alias("END"),
    ).dropDuplicates(["USAF", "WBAN"])

    return stations.select(
        [F.col(field.name).cast(field.dataType).alias(field.name) for field in STATIONS_SCHEMA.fields]
    )


def enrich_with_stations(gsod_df: DataFrame, stations_df: DataFrame) -> DataFrame:
    """Dołącza metadane stacji do obserwacji GSOD metodą broadcast left join."""
    station_cols = stations_df.select(
        F.col("USAF").alias("_STN"),
        F.col("WBAN").alias("_WBAN"),
        F.col("STATION_NAME"),
        F.col("CTRY"),
        F.col("STATE"),
        F.col("LAT"),
        F.col("LON"),
        F.col("ELEV_M"),
    )

    joined = gsod_df.join(
        F.broadcast(station_cols),
        (gsod_df["STN"] == station_cols["_STN"])
        & (gsod_df["WBAN"] == station_cols["_WBAN"]),
        how="left",
    ).drop("_STN", "_WBAN")

    return joined


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Konwersja surowych danych NOAA GSOD do typowanego formatu Parquet."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Ścieżka do centralnego pliku konfiguracyjnego YAML.",
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Użyj pliku sample.csv zamiast gsod_full.csv (tryb szybkiego testu).",
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Opcjonalne nadpisanie ścieżki wejściowej surowego pliku GSOD.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Opcjonalne nadpisanie ścieżki wyjściowej katalogu Parquet.",
    )
    parser.add_argument(
        "--no-stations",
        action="store_true",
        help="Wyłącza dołączanie metadanych stacji z pliku isd-history.csv.",
    )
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

    stations_csv_path = resolve_path(paths_cfg["raw_stations_csv"])
    stations_parquet_path = resolve_path(paths_cfg["stations_parquet"])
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

        if join_stations and stations_csv_path.exists():
            logger.info("Wczytywanie metadanych stacji z: %s", stations_csv_path)
            stations_df = load_station_metadata(spark, stations_csv_path)
            stations_df.coalesce(1).write.mode("overwrite").parquet(str(stations_parquet_path))
            logger.info("Zapisano metadane stacji w formacie Parquet: %s", stations_parquet_path)
            df = enrich_with_stations(df, stations_df)
        elif join_stations:
            logger.warning(
                "Nie znaleziono pliku metadanych stacji (%s); kontynuowanie bez złączenia.",
                stations_csv_path,
            )

        logger.info("Zapisywanie zbioru Parquet do: %s", output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        writer_df = df.coalesce(1) if args.sample else df.coalesce(output_num_files)
        writer = writer_df.write.mode("overwrite")
        if partition_by:
            writer = writer.partitionBy(*partition_by)
        writer.parquet(str(output_path))

        elapsed_write = time.perf_counter() - t0
        logger.info("Zapis Parquet zakończony w %.2f s.", elapsed_write)

        # Weryfikacja odczytu (czas, liczba rekordów, schemat)
        t_read = time.perf_counter()
        verify_df = spark.read.parquet(str(output_path))
        row_count = verify_df.count()
        elapsed_read = time.perf_counter() - t_read

        logger.info(
            "Weryfikacja odczytu udana: %d wierszy w %.2f s.",
            row_count,
            elapsed_read,
        )
        logger.info("Schemat wynikowego zbioru Parquet:")
        verify_df.printSchema()
        verify_df.show(5, truncate=False)
    finally:
        spark.stop()
        logger.info("Sesja SparkSession została poprawnie zamknięta.")


if __name__ == "__main__":
    main()
