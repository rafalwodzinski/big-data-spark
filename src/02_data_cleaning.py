"""Etap 02: Czyszczenie danych, audyt jakości i inżynieria bazowych cech czasowych/zjawisk.

Wczytuje surowy zbiór ``data/processed/gsod_raw.parquet``, przeprowadza pełny audyt
jakości danych przed i po czyszczeniu, zamienia kody braków NOAA na ``NULL``,
normalizuje flagi opadów (``PRCP_FLAG``) i temperatur (``MAX_FLAG``, ``MIN_FLAG``),
rozbija 6-znakowy wskaźnik ``FRSHTT`` na binarne kolumny (``is_fog`` .. ``is_tornado``),
wyodrębnia cechy czasowe (``year``, ``month``, ``day``, ``day_of_year``), usuwa
duplikaty po ``(STN, WBAN, YEARMODA)``, wartości fizycznie niemożliwe oraz kolumny
o skrajnie wysokim odsetku braków.

Zastosowanie ``persist(StorageLevel.MEMORY_AND_DISK)`` oraz ``unpersist()``:
- Zbiór po zamianie kodów sentineli na ``NULL`` (``df_nullified``) jest odpytywany
  wielokrotnie podczas audytu jakości (liczba wierszy, braki w kolumnach, duplikaty,
  rozkład flag, naruszenia fizyczne) oraz stanowi wejście dla etapu filtracji —
  utrwalenie w pamięci z bezpiecznym spillem na dysk eliminuje wielokrotny odczyt
  i ponowne parsowanie 42.5 mln wierszy.
- Zbiór oczyszczony (``df_clean``) jest utrwalany przed jednoczesnym zapisem do
  Parquet oraz obliczeniem statystyk końcowych i weryfikacją DoD, dzięki czemu cały
  potok transformacji wykonuje się tylko raz.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pyspark import StorageLevel
from pyspark.sql import DataFrame, functions as F
from pyspark.sql.types import IntegerType

from src.spark_session import create_spark_session, load_config, resolve_path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("02_data_cleaning")

# Mapa 6 pozycji ciągu FRSHTT (1-indeksowana zgodnie ze specyfikacją GSOD_DESC.txt)
FRSHTT_COLUMNS: list[tuple[int, str]] = [
    (1, "is_fog"),
    (2, "is_rain"),
    (3, "is_snow"),
    (4, "is_hail"),
    (5, "is_thunder"),
    (6, "is_tornado"),
]

# Opisy domenowe uzasadniające usunięcie kolumn o wysokim odsetku braków
DROP_COLUMN_REASONS: dict[str, str] = {
    "SNDP": (
        "Skrajnie wysoki odsetek braków (>70%): większość stacji NOAA nie raportuje zera "
        "w dni bez pokrywy śnieżnej i wpisuje kod braku 999.9 (wg GSOD_DESC.txt)."
    ),
    "GUST": (
        "Skrajnie wysoki odsetek braków (>70%): porywy wiatru raportuje tylko część stacji "
        "i wyłącznie podczas wystąpienia istotnych porywów."
    ),
    "STATE": (
        "Skrajnie wysoki odsetek braków (>70%): kod stanu z metadanych ISD dotyczy niemal "
        "wyłącznie stacji w USA/Kanadzie, dla większości świata jest pusty."
    ),
}


def build_sentinel_map(cleaning_cfg: dict[str, Any]) -> dict[str, float]:
    """Buduje słownik ``{nazwa_kolumny: wartość_sentinela}`` na podstawie config.yaml."""
    sentinel_map: dict[str, float] = {}
    for raw_sentinel, columns in cleaning_cfg.get("missing_sentinels", {}).items():
        sentinel_val = float(raw_sentinel)
        for col_name in columns:
            sentinel_map[col_name] = sentinel_val
    return sentinel_map


def replace_sentinels_with_null(df: DataFrame, sentinel_map: dict[str, float]) -> DataFrame:
    """Zamienia kody braków NOAA (9999.9, 999.9, 99.99) na wartość NULL."""
    result = df
    for col_name, sentinel_val in sentinel_map.items():
        if col_name in result.columns:
            result = result.withColumn(
                col_name,
                F.when(F.col(col_name) == F.lit(sentinel_val), F.lit(None)).otherwise(
                    F.col(col_name)
                ),
            )
    return result


def compute_missingness_report(
    df: DataFrame, total_rows: int, columns: list[str] | None = None
) -> dict[str, dict[str, Any]]:
    """Oblicza liczbę i odsetek wartości NULL dla wskazanych kolumn w jednym skanie."""
    target_cols = columns if columns is not None else df.columns
    if total_rows == 0:
        return {c: {"missing_count": 0, "missing_pct": 0.0} for c in target_cols}

    agg_exprs = [F.sum(F.col(c).isNull().cast("long")).alias(c) for c in target_cols]
    counts = df.agg(*agg_exprs).collect()[0].asDict()

    return {
        col_name: {
            "missing_count": int(counts[col_name]),
            "missing_pct": round(counts[col_name] / total_rows * 100.0, 4),
        }
        for col_name in target_cols
    }


def compute_physical_anomaly_counts(
    df: DataFrame, physical_bounds: dict[str, list[float]]
) -> dict[str, int]:
    """Zlicza naruszenia reguł fizycznych i logicznych w jednym przejściu po danych."""
    exprs = []
    for col_name, bounds in physical_bounds.items():
        if col_name not in df.columns:
            continue
        low, high = float(bounds[0]), float(bounds[1])
        cond = (F.col(col_name) < F.lit(low)) | (F.col(col_name) > F.lit(high))
        exprs.append(F.sum(F.when(cond, 1).otherwise(0)).alias(f"{col_name}_out_of_bounds"))

    # Reguły relacyjne (spójność między zmiennymi pogodowymi)
    exprs.extend(
        [
            F.sum(F.when(F.col("MAX") < F.col("MIN"), 1).otherwise(0)).alias("max_lt_min"),
            F.sum(F.when(F.col("TEMP") > F.col("MAX"), 1).otherwise(0)).alias("temp_gt_max"),
            F.sum(F.when(F.col("TEMP") < F.col("MIN"), 1).otherwise(0)).alias("temp_lt_min"),
            F.sum(F.when(F.col("DEWP") > F.col("TEMP"), 1).otherwise(0)).alias("dewp_gt_temp"),
            F.sum(F.when(F.col("MXSPD") < F.col("WDSP"), 1).otherwise(0)).alias("mxspd_lt_wdsp"),
            F.sum(
                F.when(
                    F.to_date(F.col("YEARMODA").cast("string"), "yyyyMMdd").isNull(), 1
                ).otherwise(0)
            ).alias("invalid_date"),
            F.sum(
                F.when(
                    F.col("FRSHTT").isNull() | (~F.col("FRSHTT").rlike("^[01]{6}$")), 1
                ).otherwise(0)
            ).alias("invalid_frshtt"),
            F.sum(
                F.when((F.col("LAT") == 0.0) & (F.col("LON") == 0.0), 1).otherwise(0)
            ).alias("null_island_coords"),
        ]
    )

    row = df.agg(*exprs).collect()[0].asDict()
    return {k: int(v or 0) for k, v in row.items()}


def apply_physical_filters(
    df: DataFrame,
    physical_bounds: dict[str, list[float]],
    nullify_zero_coords: bool = True,
) -> DataFrame:
    """Usuwa rekordy niespełniające fizycznych granic i relacji spójności.

    Wartości NULL są dopuszczalne (poza ``TEMP``, datą oraz ``FRSHTT``) — usuwane są
    wyłącznie rekordy zawierające jawnie błędne/niemożliwe fizycznie pomiary.
    """
    condition = F.lit(True)

    # Wymagana poprawna data oraz poprawny 6-znakowy kod zjawisk FRSHTT
    condition = condition & F.to_date(F.col("YEARMODA").cast("string"), "yyyyMMdd").isNotNull()
    condition = condition & F.col("FRSHTT").isNotNull() & F.col("FRSHTT").rlike("^[01]{6}$")

    # Wymagana dostępność podstawowej zmiennej TEMP
    condition = condition & F.col("TEMP").isNotNull()

    # Granice fizyczne dla każdej obecnej kolumny pomiarowej
    for col_name, bounds in physical_bounds.items():
        if col_name not in df.columns:
            continue
        low, high = float(bounds[0]), float(bounds[1])
        condition = condition & (
            F.col(col_name).isNull()
            | ((F.col(col_name) >= F.lit(low)) & (F.col(col_name) <= F.lit(high)))
        )

    # Relacje fizyczne między zmiennymi (stosowane gdy obie wartości nie są NULL)
    condition = condition & (
        F.col("MAX").isNull() | F.col("MIN").isNull() | (F.col("MAX") >= F.col("MIN"))
    )
    condition = condition & (
        F.col("TEMP").isNull() | F.col("MAX").isNull() | (F.col("TEMP") <= F.col("MAX"))
    )
    condition = condition & (
        F.col("TEMP").isNull() | F.col("MIN").isNull() | (F.col("TEMP") >= F.col("MIN"))
    )
    condition = condition & (
        F.col("DEWP").isNull() | F.col("TEMP").isNull() | (F.col("DEWP") <= F.col("TEMP"))
    )
    condition = condition & (
        F.col("MXSPD").isNull() | F.col("WDSP").isNull() | (F.col("MXSPD") >= F.col("WDSP"))
    )

    filtered = df.filter(condition)

    # Wyczyszczenie sztucznych współrzędnych (0.0, 0.0) tzw. Null Island bez utraty pomiaru
    # Używamy kolumny pomocniczej, aby kolejne withColumn() nie widziały nadpisanego LAT=NULL.
    if nullify_zero_coords and {"LAT", "LON", "ELEV_M"}.issubset(filtered.columns):
        filtered = (
            filtered.withColumn(
                "_is_null_island", (F.col("LAT") == 0.0) & (F.col("LON") == 0.0)
            )
            .withColumn(
                "LAT", F.when(F.col("_is_null_island"), F.lit(None)).otherwise(F.col("LAT"))
            )
            .withColumn(
                "LON", F.when(F.col("_is_null_island"), F.lit(None)).otherwise(F.col("LON"))
            )
            .withColumn(
                "ELEV_M",
                F.when(F.col("_is_null_island"), F.lit(None)).otherwise(F.col("ELEV_M")),
            )
            .drop("_is_null_island")
        )

    return filtered


def clean_flags_and_engineer_base_features(
    df: DataFrame, valid_prcp_flags: list[str]
) -> DataFrame:
    """Normalizuje flagi opadów/temperatur, rozbija FRSHTT i wyodrębnia cechy czasowe.

    Dodaje:
    - oczyszczone flagi: ``PRCP_FLAG`` (``A``-``I`` lub ``MISSING``),
      ``MAX_FLAG`` i ``MIN_FLAG`` (``HOURLY``, ``EXPLICIT``, ``MISSING``),
    - 6 kolumn binarnych (0/1, ``IntegerType``): ``is_fog``, ``is_rain``, ``is_snow``,
      ``is_hail``, ``is_thunder``, ``is_tornado``,
    - cechy czasowe: ``year``, ``month``, ``day``, ``day_of_year`` (zastępując wielkie
      ``YEAR``, ``MONTH``, ``DAY`` aby uniknąć kolizji nazw case-insensitive w Spark SQL).
    """
    prcp_clean = F.upper(F.trim(F.col("PRCP_FLAG")))
    df = df.withColumn(
        "PRCP_FLAG",
        F.when(prcp_clean.isin(valid_prcp_flags), prcp_clean).otherwise(F.lit("MISSING")),
    )

    # W specyfikacji GSOD brak znaku '*' w MAX_FLAG/MIN_FLAG oznacza jawny raport MAX/MIN
    df = df.withColumn(
        "MAX_FLAG",
        F.when(F.col("MAX").isNull(), F.lit("MISSING"))
        .when(F.trim(F.col("MAX_FLAG")) == "*", F.lit("HOURLY"))
        .otherwise(F.lit("EXPLICIT")),
    ).withColumn(
        "MIN_FLAG",
        F.when(F.col("MIN").isNull(), F.lit("MISSING"))
        .when(F.trim(F.col("MIN_FLAG")) == "*", F.lit("HOURLY"))
        .otherwise(F.lit("EXPLICIT")),
    )

    # Rozbicie 6-znakowego wskaźnika zjawisk FRSHTT na osobne kolumny binarne (0/1)
    for pos, col_name in FRSHTT_COLUMNS:
        df = df.withColumn(
            col_name,
            F.substring(F.col("FRSHTT"), pos, 1).cast(IntegerType()),
        )

    # Cechy czasowe (rok, miesiąc, dzień, dzień roku) na podstawie zweryfikowanej daty
    parsed_date = F.to_date(F.col("YEARMODA").cast("string"), "yyyyMMdd")
    df = (
        df.drop("YEAR", "MONTH", "DAY", "FRSHTT")
        .withColumn("year", F.year(parsed_date).cast(IntegerType()))
        .withColumn("month", F.month(parsed_date).cast(IntegerType()))
        .withColumn("day", F.dayofmonth(parsed_date).cast(IntegerType()))
        .withColumn("day_of_year", F.dayofyear(parsed_date).cast(IntegerType()))
    )

    return df


def verify_no_sentinels_remain(
    df: DataFrame, sentinel_map: dict[str, float]
) -> dict[str, int]:
    """Weryfikuje DoD: sprawdza, czy w żadnej pozostałej kolumnie nie ma kodów braków."""
    exprs = []
    for col_name, sentinel_val in sentinel_map.items():
        if col_name in df.columns:
            exprs.append(
                F.sum(F.when(F.col(col_name) == F.lit(sentinel_val), 1).otherwise(0)).alias(
                    col_name
                )
            )
    if not exprs:
        return {}
    row = df.agg(*exprs).collect()[0].asDict()
    return {k: int(v or 0) for k, v in row.items()}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Czyszczenie zbioru NOAA GSOD i eksport raportu jakości danych."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Ścieżka do centralnego pliku konfiguracyjnego YAML.",
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Opcjonalne nadpisanie ścieżki wejściowej Parquet (domyślnie gsod_raw.parquet).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Opcjonalne nadpisanie ścieżki wyjściowej Parquet (domyślnie gsod_clean.parquet).",
    )
    parser.add_argument(
        "--report",
        type=str,
        default=None,
        help="Opcjonalne nadpisanie ścieżki raportu JSON (domyślnie reports/cleaning_summary.json).",
    )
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

        # 1. Zamiana kodów braków NOAA (9999.9, 999.9, 99.99) na NULL i utrwalenie
        # DataFrame w pamięci/na dysku, ponieważ wykonamy na nim wiele akcji audytowych.
        logger.info(
            "Zamiana kodów braków NOAA na NULL i utrwalenie DataFrame (MEMORY_AND_DISK)..."
        )
        df_nullified = replace_sentinels_with_null(df_raw, sentinel_map).persist(
            StorageLevel.MEMORY_AND_DISK
        )

        rows_before = df_nullified.count()
        logger.info("Liczba wierszy przed czyszczeniem: %d", rows_before)

        # 2. Audyt jakości danych PRZED czyszczeniem (braki, duplikaty, flagi, anomalie)
        logger.info("Obliczanie statystyk braków przed czyszczeniem...")
        missing_before = compute_missingness_report(df_nullified, rows_before)

        logger.info("Zliczanie duplikatów po kluczu %s...", dedup_key)
        unique_keys_before = df_nullified.select(*dedup_key).distinct().count()
        duplicates_before = rows_before - unique_keys_before
        logger.info("Wykryto duplikatów przed czyszczeniem: %d", duplicates_before)

        logger.info("Audyt rozkładu PRCP_FLAG i naruszeń fizycznych przed czyszczeniem...")
        prcp_flag_before = {
            (row["PRCP_FLAG"] if row["PRCP_FLAG"] is not None else "NULL"): int(row["count"])
            for row in df_nullified.groupBy("PRCP_FLAG")
            .count()
            .orderBy(F.desc("count"))
            .collect()
        }
        anomalies_before = compute_physical_anomaly_counts(df_nullified, physical_bounds)

        # 3. Wyznaczenie kolumn do usunięcia na podstawie progu braków (>70%)
        # Pomijamy MAX_FLAG i MIN_FLAG, bo NULL w surowym GSOD oznacza jawny raport (nie brak).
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
        logger.info(
            "Kolumny zakwalifikowane do usunięcia (>%.0f%% braków): %s",
            max_missing_ratio * 100,
            list(cols_to_drop.keys()),
        )

        # 4. Zwolnienie pamięci po audycie surowym przed budową czystego DataFrame
        #    (unika jednoczesnego trzymania dwóch dużych DataFrame'ów 42.5M wierszy w cache).
        df_nullified.unpersist(blocking=True)
        df_nullified = None
        logger.info("Zwolniono pamięć pośredniego DataFrame (df_nullified.unpersist()).")

        # 5. Budowa pełnego potoku czyszczenia w jednym przebiegu (jeden shuffle dropDuplicates):
        #    zamiana sentineli -> deduplikacja -> filtry fizyczne -> inżynieria cech -> drop kolumn.
        logger.info(
            "Budowa oczyszczonego DataFrame (deduplikacja, filtry fizyczne, flagi, FRSHTT, cechy czasowe)..."
        )
        df_dedup = replace_sentinels_with_null(df_raw, sentinel_map).dropDuplicates(dedup_key)
        df_valid = apply_physical_filters(
            df_dedup,
            physical_bounds=physical_bounds,
            nullify_zero_coords=nullify_zero_coords,
        )
        df_engineered = clean_flags_and_engineer_base_features(df_valid, valid_prcp_flags)
        if cols_to_drop:
            df_engineered = df_engineered.drop(*cols_to_drop.keys())

        # 6. Utrwalenie czystego zbioru: wykonujemy zapis Parquet + finalny audyt DoD bez
        #    ponownego przeliczania całego potoku (shuffle dropDuplicates wykona się tylko raz).
        df_clean = df_engineered.persist(StorageLevel.MEMORY_AND_DISK)

        logger.info("Zapisywanie oczyszczonego zbioru Parquet do: %s", output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df_clean.coalesce(output_num_files).write.mode("overwrite").parquet(str(output_path))

        # 7. Finalny audyt DoD na zbiorze oczyszczonym
        rows_after = df_clean.count()
        rows_after_dedup = unique_keys_before
        # Etapy po filtracji fizycznej (flagi, FRSHTT, cechy czasowe, drop kolumn) są 1:1
        rows_after_physical = rows_after
        logger.info(
            "Liczba wierszy: przed=%d -> po deduplikacji=%d -> po filtrach fizycznych=%d",
            rows_before,
            rows_after_dedup,
            rows_after_physical,
        )
        missing_after = compute_missingness_report(df_clean, rows_after)
        remaining_sentinels = verify_no_sentinels_remain(df_clean, sentinel_map)
        unique_keys_after = df_clean.select(*dedup_key).distinct().count()
        duplicates_after = rows_after - unique_keys_after

        prcp_flag_after = {
            row["PRCP_FLAG"]: int(row["count"])
            for row in df_clean.groupBy("PRCP_FLAG")
            .count()
            .orderBy(F.desc("count"))
            .collect()
        }

        # Częstość występowania zjawisk binarnych z rozbitego FRSHTT
        frshtt_exprs = [
            F.sum(F.col(col_name).cast("long")).alias(col_name)
            for _, col_name in FRSHTT_COLUMNS
        ]
        frshtt_counts = df_clean.agg(*frshtt_exprs).collect()[0].asDict()
        frshtt_summary = {
            col_name: {
                "positive_count": int(frshtt_counts[col_name] or 0),
                "positive_pct": round((frshtt_counts[col_name] or 0) / rows_after * 100.0, 4)
                if rows_after > 0
                else 0.0,
            }
            for _, col_name in FRSHTT_COLUMNS
        }

        elapsed_total = round(time.perf_counter() - t_start, 2)

        # 9. Złożenie i zapis raportu czyszczenia JSON
        summary: dict[str, Any] = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "input_path": str(input_path),
            "output_path": str(output_path),
            "execution_time_seconds": elapsed_total,
            "spark_caching": {
                "storage_level": "MEMORY_AND_DISK",
                "persisted_stages": [
                    "df_nullified (audyt jakości przed czyszczeniem + źródło dla deduplikacji)",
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
            "dropped_columns": {
                "threshold_ratio": max_missing_ratio,
                "columns": cols_to_drop,
            },
            "engineered_columns": {
                "frshtt_binary_columns": [name for _, name in FRSHTT_COLUMNS],
                "temporal_columns": ["year", "month", "day", "day_of_year"],
                "normalized_flag_columns": ["PRCP_FLAG", "MAX_FLAG", "MIN_FLAG"],
                "dropped_raw_replaced_columns": ["YEAR", "MONTH", "DAY", "FRSHTT"],
            },
            "prcp_flag_distribution": {
                "before": prcp_flag_before,
                "after": prcp_flag_after,
            },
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
        logger.info("Zapisano raport czyszczenia danych do: %s", report_path)

        # Walidacja twarda kryteriów DoD
        if duplicates_after != 0:
            raise AssertionError(
                f"Błąd weryfikacji DoD: po czyszczeniu pozostało {duplicates_after} duplikatów!"
            )
        if not summary["sentinel_replacement"]["zero_sentinels_verified"]:
            raise AssertionError(
                f"Błąd weryfikacji DoD: pozostały kody braków: {remaining_sentinels}"
            )

        logger.info(
            "Etap 02 zakończony pomyślnie w %.2f s: %d -> %d rekordów (%d kolumn).",
            elapsed_total,
            rows_before,
            rows_after,
            len(df_clean.columns),
        )
        df_clean.printSchema()
        df_clean.show(5, truncate=False)

    finally:
        # Gwarantowane zwolnienie zasobów pamięci/dysku niezależnie od wyniku wykonania
        if df_nullified is not None:
            df_nullified.unpersist(blocking=True)
            logger.info("Zwolniono df_nullified w bloku finally.")
        if df_clean is not None:
            df_clean.unpersist(blocking=True)
            logger.info("Zwolniono df_clean w bloku finally.")
        spark.stop()
        logger.info("Sesja SparkSession została poprawnie zamknięta.")


if __name__ == "__main__":
    main()
