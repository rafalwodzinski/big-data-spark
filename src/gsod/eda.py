"""Moduł rozproszonej analizy eksploracyjnej (EDA) w Apache Spark.

Wszystkie agregacje (``summary``, ``approxQuantile``, ``Correlation``, rozproszone
histogramy, sezonowość i trendy roczne) realizowane są w Sparku; do ``pandas``
konwertowane są wyłącznie małe tabele zagregowane.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from pyspark import StorageLevel
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.stat import Correlation
from pyspark.sql import DataFrame, functions as F

logger = logging.getLogger(__name__)

FRSHTT_COLS = ["is_fog", "is_rain", "is_snow", "is_hail", "is_thunder", "is_tornado"]
FRSHTT_LABELS_PL = {
    "is_fog": "Mgła (Fog)",
    "is_rain": "Deszcz / mżawka (Rain)",
    "is_snow": "Śnieg / krupa (Snow)",
    "is_hail": "Grad (Hail)",
    "is_thunder": "Burza (Thunder)",
    "is_tornado": "Tornado / lej (Tornado)",
}


def compute_descriptive_statistics(
    df: DataFrame,
    numeric_cols: list[str],
    total_rows: int,
    rel_error: float = 0.001,
) -> pd.DataFrame:
    """Oblicza statystyki opisowe (summary + approxQuantile dla mediany i IQR) w Sparku."""
    df_stats = df.withColumn("temp_range", F.col("MAX") - F.col("MIN")).withColumn(
        "dew_depression", F.col("TEMP") - F.col("DEWP")
    )
    all_cols = [c for c in numeric_cols if c in df_stats.columns] + [
        "temp_range",
        "dew_depression",
    ]

    logger.info("Liczenie summary() dla %d kolumn numerycznych...", len(all_cols))
    summary_rows = (
        df_stats.select(*all_cols)
        .summary("count", "mean", "stddev", "min", "max")
        .collect()
    )
    summary_map: dict[str, dict[str, float]] = {c: {} for c in all_cols}
    for row in summary_rows:
        metric = row["summary"]
        for c in all_cols:
            val = row[c]
            summary_map[c][metric] = float(val) if val is not None else np.nan

    logger.info("Liczenie approxQuantile (rel_error=%.4f)...", rel_error)
    probs = [0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99]
    quantiles_list = df_stats.approxQuantile(all_cols, probs, rel_error)

    records = []
    for col_name, q_vals in zip(all_cols, quantiles_list):
        s = summary_map[col_name]
        cnt = int(s.get("count", 0))
        missing_cnt = total_rows - cnt
        missing_pct = (missing_cnt / total_rows * 100.0) if total_rows > 0 else 0.0
        q01, q05, q25, q50, q75, q95, q99 = q_vals if len(q_vals) == 7 else [np.nan] * 7
        iqr = q75 - q25 if (not np.isnan(q75) and not np.isnan(q25)) else np.nan
        records.append(
            {
                "column": col_name,
                "count": cnt,
                "missing_count": missing_cnt,
                "missing_pct": round(missing_pct, 4),
                "mean": round(s.get("mean", np.nan), 4),
                "stddev": round(s.get("stddev", np.nan), 4),
                "min": round(s.get("min", np.nan), 4),
                "q01": round(q01, 4),
                "q05": round(q05, 4),
                "q25": round(q25, 4),
                "median": round(q50, 4),
                "q75": round(q75, 4),
                "iqr": round(iqr, 4),
                "q95": round(q95, 4),
                "q99": round(q99, 4),
                "max": round(s.get("max", np.nan), 4),
            }
        )

    return pd.DataFrame(records)


def compute_class_balance_and_frshtt(
    df: DataFrame, target_col: str, train_end_year: int, total_rows: int
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Sprawdza zbalansowanie klasy docelowej oraz częstość wszystkich 6 zjawisk FRSHTT."""
    logger.info("Analiza zbalansowania klasy docelowej '%s'...", target_col)

    df_split = df.withColumn(
        "split_group",
        F.when(F.col("year") <= F.lit(train_end_year), F.lit(f"train (<={train_end_year})")).otherwise(
            F.lit(f"test (>{train_end_year})")
        ),
    )

    overall_pdf = (
        df.groupBy(target_col).agg(F.count("*").alias("count")).orderBy(target_col).toPandas()
    )
    overall_pdf["scope"] = "all"
    overall_pdf["share_pct"] = (overall_pdf["count"] / total_rows * 100.0).round(4)

    split_pdf = (
        df_split.groupBy("split_group", target_col)
        .agg(F.count("*").alias("count"))
        .orderBy("split_group", target_col)
        .toPandas()
    )
    split_totals = split_pdf.groupby("split_group")["count"].transform("sum")
    split_pdf["share_pct"] = (split_pdf["count"] / split_totals * 100.0).round(4)
    split_pdf = split_pdf.rename(columns={"split_group": "scope"})

    class_balance_pdf = pd.concat(
        [
            overall_pdf[["scope", target_col, "count", "share_pct"]],
            split_pdf[["scope", target_col, "count", "share_pct"]],
        ],
        ignore_index=True,
    )

    neg_count = int(overall_pdf.loc[overall_pdf[target_col] == 0, "count"].sum())
    pos_count = int(overall_pdf.loc[overall_pdf[target_col] == 1, "count"].sum())
    imbalance_ratio = round(neg_count / pos_count, 4) if pos_count > 0 else np.nan
    pos_rate_pct = round(pos_count / total_rows * 100.0, 4) if total_rows > 0 else 0.0

    train_mask = class_balance_pdf["scope"] == f"train (<={train_end_year})"
    train_neg = int(
        class_balance_pdf.loc[train_mask & (class_balance_pdf[target_col] == 0), "count"].sum()
    )
    train_pos = int(
        class_balance_pdf.loc[train_mask & (class_balance_pdf[target_col] == 1), "count"].sum()
    )
    train_total = train_neg + train_pos

    balance_info = {
        "target_column": target_col,
        "total_rows": total_rows,
        "negative_count": neg_count,
        "positive_count": pos_count,
        "positive_rate_pct": pos_rate_pct,
        "imbalance_ratio_neg_to_pos": imbalance_ratio,
        "temporal_split_train_end_year": train_end_year,
        "train_rows": train_total,
        "train_share_of_total_pct": round(train_total / total_rows * 100.0, 4)
        if total_rows > 0
        else 0.0,
        "train_positive_rate_pct": round(train_pos / train_total * 100.0, 4)
        if train_total > 0
        else 0.0,
        "test_rows": total_rows - train_total,
        "test_share_of_total_pct": round((total_rows - train_total) / total_rows * 100.0, 4)
        if total_rows > 0
        else 0.0,
        "recommended_balanced_weight_pos": round(train_total / (2.0 * train_pos), 4)
        if train_pos > 0
        else 1.0,
        "recommended_balanced_weight_neg": round(train_total / (2.0 * train_neg), 4)
        if train_neg > 0
        else 1.0,
    }

    frshtt_exprs = [F.sum(F.col(c).cast("long")).alias(c) for c in FRSHTT_COLS]
    frshtt_counts = df.agg(*frshtt_exprs).collect()[0].asDict()
    frshtt_pdf = pd.DataFrame(
        [
            {
                "phenomenon": c,
                "label_pl": FRSHTT_LABELS_PL[c],
                "positive_count": int(frshtt_counts[c] or 0),
                "positive_pct": round((frshtt_counts[c] or 0) / total_rows * 100.0, 4),
            }
            for c in FRSHTT_COLS
        ]
    ).sort_values("positive_count", ascending=False)

    return class_balance_pdf, frshtt_pdf, balance_info


def compute_correlations(
    df: DataFrame,
    corr_cols: list[str],
    high_corr_threshold: float = 0.70,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, int]:
    """Oblicza macierze korelacji Pearsona i Spearmana przez pyspark.ml.stat.Correlation."""
    available_cols = [c for c in corr_cols if c in df.columns]
    assembler = VectorAssembler(
        inputCols=available_cols,
        outputCol="corr_features",
        handleInvalid="skip",
    )
    vec_df = (
        assembler.transform(df.select(*available_cols))
        .select("corr_features")
        .persist(StorageLevel.MEMORY_AND_DISK)
    )

    try:
        complete_rows = vec_df.count()
        logger.info("Liczba kompletnych rekordów do korelacji: %d", complete_rows)

        pearson_mat = Correlation.corr(vec_df, "corr_features", method="pearson").head()[0]
        pearson_pdf = pd.DataFrame(
            pearson_mat.toArray(), index=available_cols, columns=available_cols
        ).round(4)

        spearman_mat = Correlation.corr(vec_df, "corr_features", method="spearman").head()[0]
        spearman_pdf = pd.DataFrame(
            spearman_mat.toArray(), index=available_cols, columns=available_cols
        ).round(4)
    finally:
        vec_df.unpersist(blocking=True)

    strong_pairs = []
    n = len(available_cols)
    for i in range(n):
        for j in range(i + 1, n):
            c1, c2 = available_cols[i], available_cols[j]
            r_p = float(pearson_pdf.loc[c1, c2])
            r_s = float(spearman_pdf.loc[c1, c2])
            if abs(r_p) >= high_corr_threshold or abs(r_s) >= high_corr_threshold:
                strong_pairs.append(
                    {
                        "feature_1": c1,
                        "feature_2": c2,
                        "pearson_r": round(r_p, 4),
                        "spearman_rho": round(r_s, 4),
                        "max_abs_corr": round(max(abs(r_p), abs(r_s)), 4),
                    }
                )
    strong_corr_pdf = (
        pd.DataFrame(strong_pairs).sort_values("max_abs_corr", ascending=False)
        if strong_pairs
        else pd.DataFrame(
            columns=["feature_1", "feature_2", "pearson_r", "spearman_rho", "max_abs_corr"]
        )
    )

    return pearson_pdf, spearman_pdf, strong_corr_pdf, complete_rows


def compute_distributed_histograms(
    df: DataFrame,
    hist_cols: list[str],
    stats_pdf: pd.DataFrame,
    num_bins: int = 40,
) -> pd.DataFrame:
    """Wylicza rozproszone histogramy kubełkowe w Sparku (zakres [q01, q99])."""
    stats_indexed = stats_pdf.set_index("column")
    all_hist_frames = []

    for col_name in hist_cols:
        if col_name not in df.columns or col_name not in stats_indexed.index:
            continue

        sub_df = df.select(F.col(col_name).alias("val")).filter(F.col("val").isNotNull())
        if col_name == "PRCP":
            sub_df = sub_df.filter(F.col("val") > 0.0)
            q_low, q_high = sub_df.approxQuantile("val", [0.0, 0.99], 0.001)
            low_bound, high_bound = float(q_low), float(q_high)
        else:
            low_bound = float(stats_indexed.loc[col_name, "q01"])
            high_bound = float(stats_indexed.loc[col_name, "q99"])

        if high_bound <= low_bound:
            continue

        bin_width = (high_bound - low_bound) / num_bins
        clipped = sub_df.filter(
            (F.col("val") >= F.lit(low_bound)) & (F.col("val") <= F.lit(high_bound))
        )
        binned = (
            clipped.withColumn(
                "bin_idx",
                F.least(
                    F.lit(num_bins - 1),
                    F.floor((F.col("val") - F.lit(low_bound)) / F.lit(bin_width)).cast("int"),
                ),
            )
            .groupBy("bin_idx")
            .agg(F.count("*").alias("count"))
            .orderBy("bin_idx")
            .toPandas()
        )

        full_bins = pd.DataFrame({"bin_idx": range(num_bins)})
        merged = full_bins.merge(binned, on="bin_idx", how="left").fillna({"count": 0})
        merged["count"] = merged["count"].astype(int)
        merged["feature"] = col_name
        merged["bin_left"] = (low_bound + merged["bin_idx"] * bin_width).round(4)
        merged["bin_right"] = (low_bound + (merged["bin_idx"] + 1) * bin_width).round(4)
        merged["bin_center"] = ((merged["bin_left"] + merged["bin_right"]) / 2.0).round(4)
        all_hist_frames.append(
            merged[["feature", "bin_idx", "bin_left", "bin_right", "bin_center", "count"]]
        )

    return pd.concat(all_hist_frames, ignore_index=True)


def compute_temporal_aggregations(
    df: DataFrame, target_col: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Oblicza zagregowaną sezonowość miesięczną (ogółem + półkule) oraz trendy roczne."""
    agg_exprs = [
        F.count("*").alias("record_count"),
        F.avg("TEMP").alias("mean_temp"),
        F.avg("MAX").alias("mean_max"),
        F.avg("MIN").alias("mean_min"),
        F.avg("DEWP").alias("mean_dewp"),
        F.avg("WDSP").alias("mean_wdsp"),
        F.avg("PRCP").alias("mean_prcp"),
        (F.avg(F.col(target_col).cast("double")) * 100.0).alias("rain_rate_pct"),
        (F.avg(F.col("is_snow").cast("double")) * 100.0).alias("snow_rate_pct"),
        (F.avg(F.col("is_fog").cast("double")) * 100.0).alias("fog_rate_pct"),
        (F.avg(F.col("is_thunder").cast("double")) * 100.0).alias("thunder_rate_pct"),
    ]

    monthly_global = df.groupBy("month").agg(*agg_exprs).withColumn("hemisphere", F.lit("Global"))
    monthly_hemi = (
        df.filter(F.col("LAT").isNotNull())
        .withColumn(
            "hemisphere",
            F.when(F.col("LAT") >= 0.0, F.lit("Northern")).otherwise(F.lit("Southern")),
        )
        .groupBy("hemisphere", "month")
        .agg(*agg_exprs)
    )

    cols_order = [
        "hemisphere",
        "month",
        "record_count",
        "mean_temp",
        "mean_max",
        "mean_min",
        "mean_dewp",
        "mean_wdsp",
        "mean_prcp",
        "rain_rate_pct",
        "snow_rate_pct",
        "fog_rate_pct",
        "thunder_rate_pct",
    ]
    monthly_pdf = (
        monthly_global.select(*cols_order)
        .unionByName(monthly_hemi.select(*cols_order))
        .orderBy("hemisphere", "month")
        .toPandas()
    )
    for c in cols_order[3:]:
        monthly_pdf[c] = monthly_pdf[c].round(4)

    yearly_pdf = (
        df.groupBy("year")
        .agg(
            F.count("*").alias("record_count"),
            F.countDistinct(F.concat_ws("-", F.col("STN"), F.col("WBAN"))).alias(
                "unique_stations"
            ),
            F.avg("TEMP").alias("mean_temp"),
            F.avg("DEWP").alias("mean_dewp"),
            F.avg("WDSP").alias("mean_wdsp"),
            F.avg("PRCP").alias("mean_prcp"),
            (F.avg(F.col(target_col).cast("double")) * 100.0).alias("rain_rate_pct"),
            (F.avg(F.col("is_snow").cast("double")) * 100.0).alias("snow_rate_pct"),
            (F.avg(F.col("is_thunder").cast("double")) * 100.0).alias("thunder_rate_pct"),
        )
        .orderBy("year")
        .toPandas()
    )
    for c in [
        "mean_temp",
        "mean_dewp",
        "mean_wdsp",
        "mean_prcp",
        "rain_rate_pct",
        "snow_rate_pct",
        "thunder_rate_pct",
    ]:
        yearly_pdf[c] = yearly_pdf[c].round(4)

    return monthly_pdf, yearly_pdf
