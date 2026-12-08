"""Moduł czyszczenia danych, audytu jakości oraz ekstrakcji bazowych cech GSOD.

Udostępnia czyste transformacje Spark DataFrame:
- zamianę kodów braków NOAA (``9999.9``, ``999.9``, ``99.99``) na ``NULL``,
- audyt braków i anomalii fizycznych/logicznych,
- filtrację fizyczną oraz czyszczenie sztucznych współrzędnych *Null Island*,
- normalizację flag (``PRCP_FLAG``, ``MAX_FLAG``, ``MIN_FLAG``), rozbicie
  ``FRSHTT`` na 6 kolumn binarnych oraz wyodrębnienie cech czasowych.
"""

from __future__ import annotations

from typing import Any

from pyspark.sql import DataFrame, functions as F
from pyspark.sql.types import IntegerType

# Mapa 6 pozycji ciągu FRSHTT (1-indeksowana zgodnie ze specyfikacją GSOD_DESC.txt)
FRSHTT_COLUMNS: list[tuple[int, str]] = [
    (1, "is_fog"),
    (2, "is_rain"),
    (3, "is_snow"),
    (4, "is_hail"),
    (5, "is_thunder"),
    (6, "is_tornado"),
]

# Opisy domenowe uzasadniające usunięcie kolumn o wysokim odsetku braków (>70%)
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

    Czyści również sztuczne współrzędne *Null Island* ``(LAT=0.0, LON=0.0)`` na ``NULL``
    bez utraty poprawnych pomiarów meteorologicznych w tych rekordach.
    """
    condition = (
        F.to_date(F.col("YEARMODA").cast("string"), "yyyyMMdd").isNotNull()
        & F.col("FRSHTT").isNotNull()
        & F.col("FRSHTT").rlike("^[01]{6}$")
        & F.col("TEMP").isNotNull()
    )

    for col_name, bounds in physical_bounds.items():
        if col_name not in df.columns:
            continue
        low, high = float(bounds[0]), float(bounds[1])
        condition = condition & (
            F.col(col_name).isNull()
            | ((F.col(col_name) >= F.lit(low)) & (F.col(col_name) <= F.lit(high)))
        )

    condition = (
        condition
        & (F.col("MAX").isNull() | F.col("MIN").isNull() | (F.col("MAX") >= F.col("MIN")))
        & (F.col("TEMP").isNull() | F.col("MAX").isNull() | (F.col("TEMP") <= F.col("MAX")))
        & (F.col("TEMP").isNull() | F.col("MIN").isNull() | (F.col("TEMP") >= F.col("MIN")))
        & (F.col("DEWP").isNull() | F.col("TEMP").isNull() | (F.col("DEWP") <= F.col("TEMP")))
        & (F.col("MXSPD").isNull() | F.col("WDSP").isNull() | (F.col("MXSPD") >= F.col("WDSP")))
    )

    filtered = df.filter(condition)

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
    """Normalizuje flagi opadów/temperatur, rozbija FRSHTT i wyodrębnia cechy czasowe."""
    prcp_clean = F.upper(F.trim(F.col("PRCP_FLAG")))
    df = df.withColumn(
        "PRCP_FLAG",
        F.when(prcp_clean.isin(valid_prcp_flags), prcp_clean).otherwise(F.lit("MISSING")),
    )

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

    for pos, col_name in FRSHTT_COLUMNS:
        df = df.withColumn(
            col_name,
            F.substring(F.col("FRSHTT"), pos, 1).cast(IntegerType()),
        )

    parsed_date = F.to_date(F.col("YEARMODA").cast("string"), "yyyyMMdd")
    return (
        df.drop("YEAR", "MONTH", "DAY", "FRSHTT")
        .withColumn("year", F.year(parsed_date).cast(IntegerType()))
        .withColumn("month", F.month(parsed_date).cast(IntegerType()))
        .withColumn("day", F.dayofmonth(parsed_date).cast(IntegerType()))
        .withColumn("day_of_year", F.dayofyear(parsed_date).cast(IntegerType()))
    )


def verify_no_sentinels_remain(
    df: DataFrame, sentinel_map: dict[str, float]
) -> dict[str, int]:
    """Weryfikuje DoD: sprawdza, czy w żadnej kolumnie nie pozostały kody braków NOAA."""
    exprs = [
        F.sum(F.when(F.col(col_name) == F.lit(sentinel_val), 1).otherwise(0)).alias(col_name)
        for col_name, sentinel_val in sentinel_map.items()
        if col_name in df.columns
    ]
    if not exprs:
        return {}
    row = df.agg(*exprs).collect()[0].asDict()
    return {k: int(v or 0) for k, v in row.items()}
