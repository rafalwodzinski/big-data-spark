"""Moduł inżynierii cech oraz budowy potoków preprocessingu ``pyspark.ml.Pipeline``.

Zawiera funkcje dla obu problemów analitycznych:
- **Problem 1 (klasyfikacja):** bezstanowe cechy domenowe i cykliczne, wagi klas
  liczone wyłącznie na zbiorze treningowym oraz etapy ``Pipeline``
  (``Imputer`` -> ``StringIndexer`` -> ``OneHotEncoder`` -> ``VectorAssembler``
  [-> ``StandardScaler``]).
- **Problem 2 (grupowanie):** agregacja 42,49 mln rekordów dziennych do wieloletnich
  profili stacji oraz dedykowany ``Pipeline`` z ``StandardScaler(withMean=False)``.
"""

from __future__ import annotations

import logging
import math
from typing import Any

from pyspark.ml import Pipeline
from pyspark.ml.feature import (
    Imputer,
    OneHotEncoder,
    StandardScaler,
    StringIndexer,
    VectorAssembler,
)
from pyspark.sql import DataFrame, functions as F
from pyspark.sql.types import DoubleType

logger = logging.getLogger(__name__)


# =============================================================================
# Problem 1: Cechy domenowe, wagi klas i preprocessing klasyfikacji
# =============================================================================


def add_stateless_domain_features(df: DataFrame, target_col: str) -> DataFrame:
    """Dodaje deterministyczne, bezstanowe cechy domenowe i cykliczne (wiersz-po-wierszu).

    Nie wykorzystuje żadnych statystyk globalnych ze zbioru (brak ryzyka Data Leakage):
    - zamienia wykryty w EDA kod braku wysokości ``ELEV_M < -500`` na ``NULL``,
    - wylicza ``temp_range = MAX - MIN`` oraz ``dew_depression = TEMP - DEWP``,
    - koduje cyklicznie miesiąc i dzień roku (``sin``/``cos``),
    - wyznacza strefę szerokości geograficznej ``lat_band``.
    """
    two_pi = 2.0 * math.pi
    return (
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


def compute_train_class_weights(train_df: DataFrame) -> tuple[DataFrame, dict[str, Any]]:
    """Wyznacza zbalansowane wagi klas ``w_c = N / (2 * N_c)`` WYŁĄCZNIE na zbiorze treningowym."""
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


def build_classification_preprocessing_stages(
    numeric_cols: list[str],
    cyclical_cols: list[str],
    categorical_cols: list[str],
    imputer_strategy: str = "median",
    imputer_rel_error: float = 0.01,
    include_scaler: bool = False,
) -> tuple[list[Any], str]:
    """Buduje listę etapów preprocessingu zamykanych wewnątrz ``pyspark.ml.Pipeline`` (Problem 1)."""
    imputed_cols = [f"{c}_imp" for c in numeric_cols]
    stages: list[Any] = [
        Imputer(
            strategy=imputer_strategy,
            relativeError=imputer_rel_error,
            inputCols=numeric_cols,
            outputCols=imputed_cols,
        )
    ]

    encoded_cols: list[str] = []
    for cat_col in categorical_cols:
        idx_col = f"{cat_col}_idx"
        ohe_col = f"{cat_col}_ohe"
        stages.append(StringIndexer(inputCol=cat_col, outputCol=idx_col, handleInvalid="keep"))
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
    """Odczytuje nazwy cech z metadanych wektora ML (``VectorAssembler``)."""
    meta = predictions_df.schema[features_col].metadata
    ml_attr = meta.get("ml_attr", {}).get("attrs", {})
    indexed: dict[int, str] = {}
    for attr_type in ("numeric", "binary", "nominal"):
        for entry in ml_attr.get(attr_type, []):
            indexed[int(entry["idx"])] = str(entry["name"])
    return [indexed[i] for i in sorted(indexed.keys())]


# =============================================================================
# Problem 2: Agregacja profili stacji i preprocessing grupowania
# =============================================================================


def aggregate_station_profiles(
    df: DataFrame, min_station_days: int = 365, min_active_months: int = 10
) -> tuple[DataFrame, int, int]:
    """Agreguje dzienne obserwacje GSOD do wieloletnich profili klimatycznych stacji."""
    logger.info(
        "Agregowanie dziennych obserwacji do profili stacji (min_days=%d, min_months=%d)...",
        min_station_days,
        min_active_months,
    )

    df_prep = df.withColumn(
        "elev_clean",
        F.when(F.col("ELEV_M") < F.lit(-500.0), F.lit(None)).otherwise(F.col("ELEV_M")),
    ).withColumn("dew_depression", F.col("TEMP") - F.col("DEWP"))

    monthly_station = df_prep.groupBy("STN", "WBAN", "month").agg(
        F.avg("TEMP").alias("month_mean_temp")
    )
    annual_amp = monthly_station.groupBy("STN", "WBAN").agg(
        F.count("month").alias("active_months"),
        (F.max("month_mean_temp") - F.min("month_mean_temp")).alias("annual_temp_amplitude"),
        F.max("month_mean_temp").alias("warmest_month_temp"),
        F.min("month_mean_temp").alias("coldest_month_temp"),
    )

    station_agg = df_prep.groupBy("STN", "WBAN").agg(
        F.count("*").alias("obs_days"),
        F.avg("TEMP").alias("mean_temp"),
        F.stddev("TEMP").alias("temp_std"),
        F.avg("dew_depression").alias("mean_dew_depression"),
        F.avg("WDSP").alias("mean_wdsp"),
        F.avg("PRCP").alias("mean_prcp"),
        F.avg(F.col("is_rain").cast("double")).alias("rain_freq"),
        F.avg(F.col("is_snow").cast("double")).alias("snow_freq"),
        F.avg(F.col("is_fog").cast("double")).alias("fog_freq"),
        F.avg(F.col("is_thunder").cast("double")).alias("thunder_freq"),
        F.first("elev_clean", ignorenulls=True).alias("elev_m"),
        F.first("LAT", ignorenulls=True).alias("LAT"),
        F.first("LON", ignorenulls=True).alias("LON"),
        F.first("CTRY", ignorenulls=True).alias("CTRY"),
        F.first("STATION_NAME", ignorenulls=True).alias("STATION_NAME"),
    )

    all_stations = station_agg.join(annual_amp, on=["STN", "WBAN"], how="inner")
    total_stations = all_stations.count()

    filtered_stations = all_stations.filter(
        (F.col("obs_days") >= F.lit(min_station_days))
        & (F.col("active_months") >= F.lit(min_active_months))
        & F.col("mean_temp").isNotNull()
        & F.col("temp_std").isNotNull()
    )
    kept_stations = filtered_stations.count()
    logger.info(
        "Stacje po agregacji: łącznie=%d, po filtracji (≥%d dni i ≥%d mies.)=%d (%.2f%%).",
        total_stations,
        min_station_days,
        min_active_months,
        kept_stations,
        kept_stations / total_stations * 100.0 if total_stations > 0 else 0.0,
    )
    return filtered_stations, total_stations, kept_stations


def build_clustering_pipeline(
    feature_cols: list[str],
    estimator: Any,
    imputer_strategy: str = "median",
) -> Pipeline:
    """Buduje potok grupowania (Imputer -> VectorAssembler -> StandardScaler) + model.

    Uwaga: ``withMean=False, withStd=True`` zachowuje identyczne odległości euklidesowe
    (translacja stałą nie zmienia ``||x - y||_2``), a zapobiega zerowemu centroidowi
    startowemu (``norm=0``), który blokuje pierwszy podział w ``BisectingKMeans``.
    """
    imputed_cols = [f"{c}_imp" for c in feature_cols]
    return Pipeline(
        stages=[
            Imputer(
                strategy=imputer_strategy,
                inputCols=feature_cols,
                outputCols=imputed_cols,
            ),
            VectorAssembler(
                inputCols=imputed_cols,
                outputCol="raw_features",
                handleInvalid="skip",
            ),
            StandardScaler(
                inputCol="raw_features",
                outputCol="features",
                withMean=False,
                withStd=True,
            ),
            estimator,
        ]
    )
