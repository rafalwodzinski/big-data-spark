"""Etap 03: Rozproszona analiza eksploracyjna (EDA) i statystyczna w Apache Spark.

Wczytuje oczyszczony zbiór ``data/processed/gsod_clean.parquet`` i wykonuje
wszystkie ciężkie obliczenia statystyczne w sposób rozproszony w Sparku:
- podstawowe statystyki opisowe (``summary()``) oraz kwartyle, medianę i rozstęp
  międzykwartylowy IQR (``approxQuantile``),
- analizę zbalansowania klasy docelowej Problemu 1 (``is_rain`` — ogółem, w latach
  oraz w podziale czasowym train/test) i częstości wszystkich zjawisk ``FRSHTT``,
- macierze korelacji Pearsona i Spearmana przez ``pyspark.ml.stat.Correlation``
  wraz z identyfikacją silnie współliniowych par cech (``|r| >= 0.70``),
- rozproszone agregacje pod wizualizacje (histogramy kubełkowe, sezonowość
  miesięczną z podziałem na półkule, trendy roczne).

Do ``pandas`` konwertowane są wyłącznie niewielkie tabele zagregowane (kilkanaście
do kilkuset wierszy) — nigdzie nie wywołuje się ``.collect()`` ani ``.toPandas()``
na pełnym zbiorze 42.5 mln rekordów.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from pyspark import StorageLevel
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.stat import Correlation
from pyspark.sql import DataFrame, functions as F

from src.spark_session import create_spark_session, load_config, resolve_path

# Ustawienie bezekranowego backendu Matplotlib (bezpieczne dla uruchamiania w CLI/serwerze)
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("03_eda_statistics")

FRSHTT_COLS = ["is_fog", "is_rain", "is_snow", "is_hail", "is_thunder", "is_tornado"]
FRSHTT_LABELS_PL = {
    "is_fog": "Mgła (Fog)",
    "is_rain": "Deszcz / mżawka (Rain)",
    "is_snow": "Śnieg / krupa (Snow)",
    "is_hail": "Grad (Hail)",
    "is_thunder": "Burza (Thunder)",
    "is_tornado": "Tornado / lej (Tornado)",
}
FEATURE_UNITS_PL = {
    "TEMP": "Średnia temperatura [°F]",
    "DEWP": "Punkt rosy [°F]",
    "SLP": "Ciśnienie na poziomie morza [mb]",
    "WDSP": "Średnia prędkość wiatru [węzły]",
    "VISIB": "Widoczność [mile]",
    "PRCP": "Opad dobowy > 0 [cale]",
}


def compute_descriptive_statistics(
    df: DataFrame,
    numeric_cols: list[str],
    total_rows: int,
    rel_error: float = 0.001,
) -> pd.DataFrame:
    """Oblicza statystyki opisowe (summary + approxQuantile dla mediany i IQR) w Sparku."""
    # Dodajemy dwie pochodne cechy domenowe planowane w Problemie 1 (Issue #4)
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

    logger.info(
        "Liczenie przybliżonych kwantyli (approxQuantile, rel_error=%.4f)...", rel_error
    )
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
    """Sprawdza zbalansowanie klasy docelowej oraz częstość zjawisk FRSHTT."""
    logger.info("Analiza zbalansowania klasy docelowej '%s'...", target_col)

    # 1. Ogólny rozkład klasy docelowej + rozkład w podziale czasowym (train <= train_end_year vs test)
    df_split = df.withColumn(
        "split_group",
        F.when(F.col("year") <= F.lit(train_end_year), F.lit(f"train (<={train_end_year})")).otherwise(
            F.lit(f"test (>{train_end_year})")
        ),
    )

    overall_pdf = (
        df.groupBy(target_col)
        .agg(F.count("*").alias("count"))
        .orderBy(target_col)
        .toPandas()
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

    # Wagi klas na zbiorze treningowym (informacja pod Problem 1)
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

    # 2. Częstość wszystkich 6 zjawisk FRSHTT (w jednym skanie)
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
    """Oblicza macierze korelacji Pearsona i Spearmana za pomocą pyspark.ml.stat.Correlation."""
    available_cols = [c for c in corr_cols if c in df.columns]
    logger.info(
        "Przygotowanie wektora cech do korelacji (%d kolumn, handleInvalid='skip')...",
        len(available_cols),
    )

    # VectorAssembler z handleInvalid="skip" bezpiecznie pomija wiersze z dowolnym NULL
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

        logger.info("Liczenie macierzy korelacji Pearsona...")
        pearson_mat = Correlation.corr(vec_df, "corr_features", method="pearson").head()[0]
        pearson_pdf = pd.DataFrame(
            pearson_mat.toArray(), index=available_cols, columns=available_cols
        ).round(4)

        logger.info("Liczenie macierzy korelacji Spearmana...")
        spearman_mat = Correlation.corr(vec_df, "corr_features", method="spearman").head()[0]
        spearman_pdf = pd.DataFrame(
            spearman_mat.toArray(), index=available_cols, columns=available_cols
        ).round(4)
    finally:
        vec_df.unpersist(blocking=True)

    # Identyfikacja silnie skorelowanych par (|r| >= próg dla Pearsona lub Spearmana)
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
    """Wylicza rozproszone histogramy kubełkowe w Sparku (w zakresie [q01, q99]).

    Dla kolumny ``PRCP`` rozkład liczony jest dla dni z niezerowym opadem (``PRCP > 0``),
    ponieważ większość obserwacji ma wartość 0.0 i zdominowałaby oś Y.
    """
    logger.info("Liczenie rozproszonych histogramów (%d kubełków) dla %s...", num_bins, hist_cols)
    stats_indexed = stats_pdf.set_index("column")
    all_hist_frames = []

    for col_name in hist_cols:
        if col_name not in df.columns or col_name not in stats_indexed.index:
            continue

        sub_df = df.select(F.col(col_name).alias("val")).filter(F.col("val").isNotNull())
        if col_name == "PRCP":
            # Dla opadów skupiamy się na dniach z mierzalnym opadem (PRCP > 0) w zakresie do 99. percentyla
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

        # Uzupełnienie ewentualnych pustych kubełków zerem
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
    logger.info("Liczenie agregacji sezonowości miesięcznej i trendów rocznych...")

    # Sezonowość miesięczna z podziałem na półkulę północną (LAT >= 0) i południową (LAT < 0)
    monthly_global = (
        df.groupBy("month")
        .agg(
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
        )
        .withColumn("hemisphere", F.lit("Global"))
    )

    monthly_hemi = (
        df.filter(F.col("LAT").isNotNull())
        .withColumn(
            "hemisphere",
            F.when(F.col("LAT") >= 0.0, F.lit("Northern")).otherwise(F.lit("Southern")),
        )
        .groupBy("hemisphere", "month")
        .agg(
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
        )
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

    # Trendy roczne (2007-2019)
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


def plot_correlation_heatmap(
    corr_pdf: pd.DataFrame,
    title: str,
    output_path: Path,
) -> None:
    """Generuje i zapisuje mapę ciepła macierzy korelacji."""
    sns.set_theme(style="white", context="notebook")
    fig, ax = plt.subplots(figsize=(13, 10.5))
    mask = np.triu(np.ones_like(corr_pdf, dtype=bool), k=1)
    sns.heatmap(
        corr_pdf,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        vmin=-1.0,
        vmax=1.0,
        center=0.0,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8, "label": "Współczynnik korelacji"},
        annot_kws={"size": 8.5},
        ax=ax,
    )
    ax.set_title(title, fontsize=14, fontweight="bold", pad=16)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_feature_distributions(
    hist_pdf: pd.DataFrame, stats_pdf: pd.DataFrame, output_path: Path
) -> None:
    """Generuje panel 2x3 rozkładów głównych cech z zaznaczoną medianą i IQR."""
    sns.set_theme(style="whitegrid", context="notebook")
    features = hist_pdf["feature"].unique().tolist()
    stats_idx = stats_pdf.set_index("column")

    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5))
    axes_flat = axes.flatten()
    palette = sns.color_palette("deep", len(features))

    for ax, feat, color in zip(axes_flat, features, palette):
        sub = hist_pdf[hist_pdf["feature"] == feat]
        widths = (sub["bin_right"] - sub["bin_left"]).values
        ax.bar(
            sub["bin_center"],
            sub["count"] / 1e6,
            width=widths * 0.92,
            color=color,
            alpha=0.82,
            edgecolor="white",
            linewidth=0.4,
        )
        if feat in stats_idx.index and feat != "PRCP":
            med = stats_idx.loc[feat, "median"]
            q25 = stats_idx.loc[feat, "q25"]
            q75 = stats_idx.loc[feat, "q75"]
            ax.axvline(med, color="#d62728", linestyle="-", linewidth=1.8, label=f"Mediana: {med:.1f}")
            ax.axvspan(q25, q75, color="#ff7f0e", alpha=0.16, label=f"IQR: [{q25:.1f}, {q75:.1f}]")
            ax.legend(fontsize=8.5, loc="upper right", frameon=True)
        elif feat == "PRCP":
            ax.text(
                0.97,
                0.92,
                "Tylko dni z PRCP > 0\n(zakres do 99. percentyla)",
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=8.5,
                bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.85},
            )

        ax.set_title(FEATURE_UNITS_PL.get(feat, feat), fontsize=11, fontweight="bold")
        ax.set_xlabel(feat, fontsize=9.5)
        ax.set_ylabel("Liczba obserwacji [mln]", fontsize=9.5)

    for ax in axes_flat[len(features) :]:
        ax.axis("off")

    fig.suptitle(
        "Rozkłady głównych cech meteorologicznych (zakres 1.–99. percentyl, N = 42.49 mln)",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_class_balance_and_frshtt(
    class_balance_pdf: pd.DataFrame,
    frshtt_pdf: pd.DataFrame,
    target_col: str,
    balance_info: dict[str, Any],
    output_path: Path,
) -> None:
    """Generuje wykres zbalansowania klasy docelowej (ogółem i train/test) oraz zjawisk FRSHTT."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.8))

    # Panel 1: Zbalansowanie klasy is_rain w podziale all / train / test
    plot_cb = class_balance_pdf.copy()
    plot_cb["klasa"] = plot_cb[target_col].map({0: "Brak deszczu (0)", 1: "Deszcz (1)"})
    train_label = f"Trening\n(≤{balance_info['temporal_split_train_end_year']})"
    test_label = f"Test\n(>{balance_info['temporal_split_train_end_year']})"
    scope_labels = {
        "all": "Cały zbiór\n(2007–2019)",
        f"train (<={balance_info['temporal_split_train_end_year']})": train_label,
        f"test (>{balance_info['temporal_split_train_end_year']})": test_label,
    }
    plot_cb["zakres"] = plot_cb["scope"].map(scope_labels)

    sns.barplot(
        data=plot_cb,
        x="zakres",
        y="share_pct",
        hue="klasa",
        order=["Cały zbiór\n(2007–2019)", train_label, test_label],
        palette=["#4c72b0", "#dd8452"],
        ax=ax1,
    )
    for container in ax1.containers:
        ax1.bar_label(container, fmt="%.1f%%", padding=3, fontsize=9)
    ax1.set_ylim(0, 92)
    ax1.set_title(
        f"Zbalansowanie zmiennej celu '{target_col}'\n"
        f"(stosunek klas 0:1 = {balance_info['imbalance_ratio_neg_to_pos']:.2f}:1)",
        fontsize=12,
        fontweight="bold",
    )
    ax1.set_xlabel("")
    ax1.set_ylabel("Udział obserwacji [%]", fontsize=10)
    ax1.legend(title="Klasa", frameon=True)

    # Panel 2: Częstość wszystkich 6 zjawisk FRSHTT
    frshtt_sorted = frshtt_pdf.sort_values("positive_pct", ascending=True)
    bars = ax2.barh(
        frshtt_sorted["label_pl"],
        frshtt_sorted["positive_pct"],
        color=sns.color_palette("viridis", len(frshtt_sorted)),
    )
    for bar, (_, row) in zip(bars, frshtt_sorted.iterrows()):
        cnt = int(row["positive_count"])
        cnt_str = f"{cnt / 1e6:.2f} mln" if cnt >= 100_000 else f"{cnt:,}".replace(",", " ")
        pct_str = f"{row['positive_pct']:.3f}%" if row["positive_pct"] < 0.1 else f"{row['positive_pct']:.2f}%"
        ax2.text(
            bar.get_width() + 0.4,
            bar.get_y() + bar.get_height() / 2.0,
            f"{pct_str} ({cnt_str})",
            va="center",
            fontsize=9,
        )
    ax2.set_xlim(0, frshtt_sorted["positive_pct"].max() * 1.38)
    ax2.set_title("Częstość występowania zjawisk pogodowych (FRSHTT)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Odsetek dni z wystąpieniem zjawiska [%]", fontsize=10)
    ax2.set_ylabel("")

    plt.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_seasonality_and_trends(
    monthly_pdf: pd.DataFrame,
    yearly_pdf: pd.DataFrame,
    train_end_year: int,
    output_path: Path,
) -> None:
    """Generuje panel 2x2 sezonowości miesięcznej (półkule) oraz trendów rocznych."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10))
    months = list(range(1, 13))
    month_names = ["Sty", "Lut", "Mar", "Kwi", "Maj", "Cze", "Lip", "Sie", "Wrz", "Paź", "Lis", "Gru"]

    hemi_palette = {"Northern": "#d62728", "Southern": "#1f77b4", "Global": "#2ca02c"}
    hemi_labels = {
        "Northern": "Półkula północna (LAT ≥ 0)",
        "Southern": "Półkula południowa (LAT < 0)",
        "Global": "Globalnie",
    }

    # 1. Sezonowość temperatury wg półkul
    ax = axes[0, 0]
    for hemi in ["Northern", "Southern", "Global"]:
        sub = monthly_pdf[monthly_pdf["hemisphere"] == hemi].sort_values("month")
        ls = "--" if hemi == "Global" else "-"
        ax.plot(
            sub["month"],
            sub["mean_temp"],
            marker="o",
            linestyle=ls,
            linewidth=2.0,
            color=hemi_palette[hemi],
            label=hemi_labels[hemi],
        )
    ax.set_xticks(months)
    ax.set_xticklabels(month_names)
    ax.set_title("Sezonowość średniej temperatury wg półkul", fontsize=11.5, fontweight="bold")
    ax.set_ylabel("Średnia temperatura [°F]")
    ax.legend(fontsize=8.5, frameon=True)

    # 2. Sezonowość częstości zjawisk (deszcz, śnieg, mgła, burza) — globalnie
    ax = axes[0, 1]
    sub_glob = monthly_pdf[monthly_pdf["hemisphere"] == "Global"].sort_values("month")
    ax.plot(sub_glob["month"], sub_glob["rain_rate_pct"], marker="o", linewidth=2.0, label="Deszcz (is_rain)")
    ax.plot(sub_glob["month"], sub_glob["snow_rate_pct"], marker="s", linewidth=2.0, label="Śnieg (is_snow)")
    ax.plot(sub_glob["month"], sub_glob["fog_rate_pct"], marker="^", linewidth=2.0, label="Mgła (is_fog)")
    ax.plot(sub_glob["month"], sub_glob["thunder_rate_pct"], marker="d", linewidth=2.0, label="Burza (is_thunder)")
    ax.set_xticks(months)
    ax.set_xticklabels(month_names)
    ax.set_title("Sezonowość zjawisk pogodowych (globalnie)", fontsize=11.5, fontweight="bold")
    ax.set_ylabel("Odsetek dni ze zjawiskiem [%]")
    ax.legend(fontsize=8.5, frameon=True)

    # 3. Liczba obserwacji i stacji w kolejnych latach + granica podziału train/test
    ax = axes[1, 0]
    colors_bar = [
        "#4c72b0" if y <= train_end_year else "#dd8452" for y in yearly_pdf["year"]
    ]
    ax.bar(yearly_pdf["year"], yearly_pdf["record_count"] / 1e6, color=colors_bar, alpha=0.88)
    ax.axvline(
        train_end_year + 0.5,
        color="#c44e52",
        linestyle="--",
        linewidth=2.0,
        label=f"Granica podziału: train ≤ {train_end_year} | test > {train_end_year}",
    )
    ax.set_xticks(yearly_pdf["year"])
    ax.tick_params(axis="x", rotation=45)
    ax.set_title("Liczba dziennych obserwacji w latach 2007–2019", fontsize=11.5, fontweight="bold")
    ax.set_ylabel("Liczba obserwacji [mln]")
    ax.legend(fontsize=8.5, loc="lower right", frameon=True)

    # 4. Stabilność zmiennej celu (is_rain) oraz średniej temperatury w czasie
    ax = axes[1, 1]
    ax_twin = ax.twinx()
    l1 = ax.plot(
        yearly_pdf["year"],
        yearly_pdf["rain_rate_pct"],
        marker="o",
        linewidth=2.2,
        color="#1f77b4",
        label="Odsetek dni z deszczem [%]",
    )
    l2 = ax_twin.plot(
        yearly_pdf["year"],
        yearly_pdf["mean_temp"],
        marker="s",
        linewidth=2.0,
        linestyle="--",
        color="#d62728",
        label="Średnia temperatura [°F]",
    )
    ax.axvline(train_end_year + 0.5, color="#555555", linestyle=":", linewidth=1.6)
    ax.set_xticks(yearly_pdf["year"])
    ax.tick_params(axis="x", rotation=45)
    ax.set_title("Stabilność odsetka deszczu i temperatury w latach 2007–2019", fontsize=11.5, fontweight="bold")
    ax.set_ylabel("Odsetek dni z is_rain [%]", color="#1f77b4")
    ax_twin.set_ylabel("Średnia temperatura [°F]", color="#d62728")
    lines = l1 + l2
    labels = [line.get_label() for line in lines]
    ax.legend(lines, labels, fontsize=8.5, loc="upper left", frameon=True)

    fig.suptitle(
        "Sezonowość miesięczna oraz stabilność czasowa zbioru NOAA GSOD (2007–2019)",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rozproszona analiza eksploracyjna (EDA) na oczyszczonym zbiorze GSOD."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Ścieżka do centralnego pliku konfiguracyjnego YAML.",
    )
    parser.add_argument(
        "--plots-only",
        action="store_true",
        help="Regeneruje wyłącznie wykresy z istniejących tabel reports/eda_*.csv (bez uruchamiania Sparka).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    paths_cfg = cfg["paths"]
    eda_cfg = cfg.get("eda", {})
    split_cfg = cfg.get("split", {})

    input_path = resolve_path(paths_cfg["clean_parquet"])
    reports_dir = resolve_path(paths_cfg["reports_dir"])
    figures_dir = resolve_path(paths_cfg["figures_dir"])
    eda_summary_path = resolve_path(
        paths_cfg.get("eda_summary_json", "reports/eda_summary.json")
    )

    target_col = str(eda_cfg.get("target_column", "is_rain"))
    numeric_cols = list(eda_cfg.get("numeric_columns", []))
    corr_cols = list(eda_cfg.get("correlation_columns", []))
    hist_cols = list(eda_cfg.get("histogram_columns", []))
    hist_bins = int(eda_cfg.get("histogram_bins", 40))
    rel_error = float(eda_cfg.get("quantile_relative_error", 0.001))
    high_corr_threshold = float(eda_cfg.get("high_correlation_threshold", 0.70))
    train_end_year = int(split_cfg.get("train_end_year", 2015))

    if not input_path.exists():
        raise FileNotFoundError(f"Nie znaleziono oczyszczonego zbioru Parquet: {input_path}")

    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Szybki tryb regeneracji wykresów na podstawie wcześniej wyliczonych tabel CSV
    if args.plots_only:
        logger.info("Tryb --plots-only: wczytywanie zagregowanych tabel z %s...", reports_dir)
        with eda_summary_path.open("r", encoding="utf-8") as fh:
            prev_summary = json.load(fh)
        stats_pdf = pd.read_csv(reports_dir / "eda_descriptive_stats.csv")
        class_balance_pdf = pd.read_csv(reports_dir / "eda_class_balance.csv")
        frshtt_pdf = pd.read_csv(reports_dir / "eda_frshtt_frequencies.csv")
        pearson_pdf = pd.read_csv(reports_dir / "eda_corr_pearson.csv", index_col=0)
        spearman_pdf = pd.read_csv(reports_dir / "eda_corr_spearman.csv", index_col=0)
        hist_pdf = pd.read_csv(reports_dir / "eda_histograms.csv")
        monthly_pdf = pd.read_csv(reports_dir / "eda_monthly_seasonality.csv")
        yearly_pdf = pd.read_csv(reports_dir / "eda_yearly_trends.csv")
        corr_rows = int(prev_summary["correlation_complete_rows"])
        balance_info = prev_summary["class_balance"]

        plot_correlation_heatmap(
            pearson_pdf,
            title=f"Macierz korelacji Pearsona (N = {corr_rows:,} kompletnych obserwacji)",
            output_path=figures_dir / "01_correlation_heatmap_pearson.png",
        )
        plot_correlation_heatmap(
            spearman_pdf,
            title=f"Macierz korelacji rang Spearmana (N = {corr_rows:,} kompletnych obserwacji)",
            output_path=figures_dir / "02_correlation_heatmap_spearman.png",
        )
        plot_feature_distributions(
            hist_pdf, stats_pdf, output_path=figures_dir / "03_feature_distributions.png"
        )
        plot_class_balance_and_frshtt(
            class_balance_pdf,
            frshtt_pdf,
            target_col,
            balance_info,
            output_path=figures_dir / "04_class_balance_and_frshtt.png",
        )
        plot_seasonality_and_trends(
            monthly_pdf,
            yearly_pdf,
            train_end_year=train_end_year,
            output_path=figures_dir / "05_seasonality_and_yearly_trends.png",
        )
        logger.info("Zregenerowano wszystkie 5 wykresów w %s.", figures_dir)
        return

    t_start = time.perf_counter()
    spark = create_spark_session(config=cfg, app_name="GSOD_03_EDA_Statistics")

    df: DataFrame | None = None
    try:
        logger.info("Wczytywanie oczyszczonego zbioru Parquet z: %s", input_path)
        df = spark.read.parquet(str(input_path)).persist(StorageLevel.MEMORY_AND_DISK)
        total_rows = df.count()
        logger.info("Utrwalono zbiór w MEMORY_AND_DISK: %d rekordów.", total_rows)

        # 1. Statystyki opisowe (summary + approxQuantile dla mediany i IQR)
        stats_pdf = compute_descriptive_statistics(
            df, numeric_cols=numeric_cols, total_rows=total_rows, rel_error=rel_error
        )
        stats_csv = reports_dir / "eda_descriptive_stats.csv"
        stats_pdf.to_csv(stats_csv, index=False)
        logger.info("Zapisano statystyki opisowe: %s", stats_csv)

        # 2. Rozkład klas zmiennej celu (Problem 1) oraz częstość zjawisk FRSHTT
        class_balance_pdf, frshtt_pdf, balance_info = compute_class_balance_and_frshtt(
            df, target_col=target_col, train_end_year=train_end_year, total_rows=total_rows
        )
        class_balance_csv = reports_dir / "eda_class_balance.csv"
        frshtt_csv = reports_dir / "eda_frshtt_frequencies.csv"
        class_balance_pdf.to_csv(class_balance_csv, index=False)
        frshtt_pdf.to_csv(frshtt_csv, index=False)
        logger.info("Zapisano rozkład klas i zjawisk FRSHTT: %s, %s", class_balance_csv, frshtt_csv)

        # 3. Macierze korelacji Pearsona i Spearmana (pyspark.ml.stat.Correlation)
        pearson_pdf, spearman_pdf, strong_corr_pdf, corr_rows = compute_correlations(
            df, corr_cols=corr_cols, high_corr_threshold=high_corr_threshold
        )
        pearson_csv = reports_dir / "eda_corr_pearson.csv"
        spearman_csv = reports_dir / "eda_corr_spearman.csv"
        strong_corr_csv = reports_dir / "eda_strong_correlations.csv"
        pearson_pdf.to_csv(pearson_csv)
        spearman_pdf.to_csv(spearman_csv)
        strong_corr_pdf.to_csv(strong_corr_csv, index=False)
        logger.info(
            "Zapisano macierze korelacji (z %d kompletnych rekordów, wykryto %d silnych par |r| >= %.2f).",
            corr_rows,
            len(strong_corr_pdf),
            high_corr_threshold,
        )

        # 4. Zagregowane dane do wizualizacji (histogramy, sezonowość miesięczna, trendy roczne)
        hist_pdf = compute_distributed_histograms(
            df, hist_cols=hist_cols, stats_pdf=stats_pdf, num_bins=hist_bins
        )
        monthly_pdf, yearly_pdf = compute_temporal_aggregations(df, target_col=target_col)

        hist_csv = reports_dir / "eda_histograms.csv"
        monthly_csv = reports_dir / "eda_monthly_seasonality.csv"
        yearly_csv = reports_dir / "eda_yearly_trends.csv"
        hist_pdf.to_csv(hist_csv, index=False)
        monthly_pdf.to_csv(monthly_csv, index=False)
        yearly_pdf.to_csv(yearly_csv, index=False)
        logger.info("Zapisano zagregowane tabele do wizualizacji.")

        # 5. Generowanie i zapis wykresów w reports/figures/ (wyłącznie z małych tabel pandas)
        fig_pearson = figures_dir / "01_correlation_heatmap_pearson.png"
        fig_spearman = figures_dir / "02_correlation_heatmap_spearman.png"
        fig_dists = figures_dir / "03_feature_distributions.png"
        fig_balance = figures_dir / "04_class_balance_and_frshtt.png"
        fig_season = figures_dir / "05_seasonality_and_yearly_trends.png"

        logger.info("Generowanie wykresów EDA w %s...", figures_dir)
        plot_correlation_heatmap(
            pearson_pdf,
            title=f"Macierz korelacji Pearsona (N = {corr_rows:,} kompletnych obserwacji)",
            output_path=fig_pearson,
        )
        plot_correlation_heatmap(
            spearman_pdf,
            title=f"Macierz korelacji rang Spearmana (N = {corr_rows:,} kompletnych obserwacji)",
            output_path=fig_spearman,
        )
        plot_feature_distributions(hist_pdf, stats_pdf, output_path=fig_dists)
        plot_class_balance_and_frshtt(
            class_balance_pdf, frshtt_pdf, target_col, balance_info, output_path=fig_balance
        )
        plot_seasonality_and_trends(
            monthly_pdf, yearly_pdf, train_end_year=train_end_year, output_path=fig_season
        )

        # Top korelacje cech ze zmienną celu (is_rain)
        target_corr_pearson = (
            pearson_pdf[target_col].drop(labels=[target_col]).sort_values(key=abs, ascending=False)
        )
        target_corr_spearman = (
            spearman_pdf[target_col].drop(labels=[target_col]).sort_values(key=abs, ascending=False)
        )

        elapsed = round(time.perf_counter() - t_start, 2)
        summary = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "input_path": str(input_path),
            "execution_time_seconds": elapsed,
            "total_rows": total_rows,
            "correlation_complete_rows": corr_rows,
            "correlation_complete_pct": round(corr_rows / total_rows * 100.0, 4)
            if total_rows > 0
            else 0.0,
            "high_correlation_threshold": high_corr_threshold,
            "strong_correlations": strong_corr_pdf.to_dict(orient="records"),
            "target_correlations_pearson": {
                k: round(float(v), 4) for k, v in target_corr_pearson.items()
            },
            "target_correlations_spearman": {
                k: round(float(v), 4) for k, v in target_corr_spearman.items()
            },
            "class_balance": balance_info,
            "generated_csv_reports": [
                str(stats_csv),
                str(class_balance_csv),
                str(frshtt_csv),
                str(pearson_csv),
                str(spearman_csv),
                str(strong_corr_csv),
                str(hist_csv),
                str(monthly_csv),
                str(yearly_csv),
            ],
            "generated_figures": [
                str(fig_pearson),
                str(fig_spearman),
                str(fig_dists),
                str(fig_balance),
                str(fig_season),
            ],
        }
        with eda_summary_path.open("w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2, ensure_ascii=False)

        logger.info("Etap 03 (EDA) zakończony pomyślnie w %.2f s.", elapsed)
        logger.info("Zapisano podsumowanie EDA: %s", eda_summary_path)
    finally:
        if df is not None:
            df.unpersist(blocking=True)
            logger.info("Zwolniono pamięć DataFrame EDA (df.unpersist()).")
        spark.stop()
        logger.info("Sesja SparkSession została poprawnie zamknięta.")


if __name__ == "__main__":
    main()
