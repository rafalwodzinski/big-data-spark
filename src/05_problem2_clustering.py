"""Etap 05 (Problem 2 — Wariant A): Grupowanie stref klimatycznych stacji pogodowych.

Rozwiązuje drugi, w pełni niezależny problem analityczny (uczenie nienadzorowane)
na podstawie oczyszczonego zbioru ``data/processed/gsod_clean.parquet``:
1. Agreguje 42.49 mln dziennych obserwacji w Sparku do profili wieloletnich stacji
   pogodowych (średnia temperatura, odchylenie standardowe, amplituda roczna z 12
   miesięcy, średnia depresja punktu rosy, średni wiatr, średni opad, częstości
   deszczu, śniegu, mgły i burz oraz wysokość n.p.m.) i utrwala wynik przez ``.cache()``.
   Współrzędne ``LAT``/``LON`` celowo nie wchodzą do wektora cech — służą później jako
   niezależna walidacja geograficzna (mapa świata stref klimatycznych).
2. Buduje dedykowany ``pyspark.ml.Pipeline``: ``Imputer(median)`` ->
   ``VectorAssembler`` -> ``StandardScaler`` (standaryzacja niezbędna dla metryki
   euklidesowej) -> algorytm grupowania.
3. Trenuje i porównuje dwa różne algorytmy: ``KMeans`` oraz ``BisectingKMeans``
   (ze stałym ``seed=42``) dla siatki ``k = 3..8`` (12 konfiguracji).
4. Ocenia każdą konfigurację za pomocą **Silhouette Score** (``ClusteringEvaluator``)
   oraz kosztu wewnętrznego **WSSSE** (``trainingCost``).
5. Wybiera optymalne ``k``, wyznacza profile statystyczne klastrów, nadaje im
   interpretacje klimatyczne, zapisuje modele do ``models/problem2_kmeans/`` oraz
   ``models/problem2_bisecting/`` (z weryfikacją ponownego wczytania), eksportuje
   metryki do ``reports/problem2_metrics.json`` i generuje 3 wykresy.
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
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.clustering import BisectingKMeans, KMeans
from pyspark.ml.evaluation import ClusteringEvaluator
from pyspark.ml.feature import Imputer, StandardScaler, VectorAssembler
from pyspark.sql import DataFrame, functions as F

from src.spark_session import create_spark_session, load_config, resolve_path

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("05_problem2_clustering")

FEATURE_LABELS_PL = {
    "mean_temp": "Śr. temp. [°F]",
    "temp_std": "Odch. std. temp. [°F]",
    "annual_temp_amplitude": "Amplituda roczna [°F]",
    "mean_dew_depression": "Depresja p. rosy [°F]",
    "mean_wdsp": "Śr. wiatr [węzły]",
    "mean_prcp": "Śr. opad [cale/dzień]",
    "rain_freq": "Częstość deszczu",
    "snow_freq": "Częstość śniegu",
    "fog_freq": "Częstość mgły",
    "thunder_freq": "Częstość burz",
    "elev_m": "Wysokość [m n.p.m.]",
}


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

    # 1. Średnie miesięczne per stacja -> prawdziwa amplituda roczna (max mies. - min mies.)
    monthly_station = df_prep.groupBy("STN", "WBAN", "month").agg(
        F.avg("TEMP").alias("month_mean_temp")
    )
    annual_amp = monthly_station.groupBy("STN", "WBAN").agg(
        F.count("month").alias("active_months"),
        (F.max("month_mean_temp") - F.min("month_mean_temp")).alias("annual_temp_amplitude"),
        F.max("month_mean_temp").alias("warmest_month_temp"),
        F.min("month_mean_temp").alias("coldest_month_temp"),
    )

    # 2. Główne statystyki wieloletnie per stacja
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
    """Buduje dedykowany potok preprocessingu (Imputer -> VectorAssembler -> StandardScaler) + model."""
    imputed_cols = [f"{c}_imp" for c in feature_cols]
    imputer = Imputer(
        strategy=imputer_strategy,
        inputCols=feature_cols,
        outputCols=imputed_cols,
    )
    assembler = VectorAssembler(
        inputCols=imputed_cols,
        outputCol="raw_features",
        handleInvalid="skip",
    )
    # Uwaga: withMean=False, withStd=True zachowuje identyczne odległości euklidesowe
    # (przesunięcie stałą nie zmienia ||x - y||_2), a jednocześnie zapobiega zerowemu
    # centroidowi startowemu (norm=0), który blokuje pierwszy podział w BisectingKMeans.
    scaler = StandardScaler(
        inputCol="raw_features",
        outputCol="features",
        withMean=False,
        withStd=True,
    )
    return Pipeline(stages=[imputer, assembler, scaler, estimator])


def assign_climate_interpretations(profiles_pdf: pd.DataFrame) -> pd.DataFrame:
    """Nadaje czytelne etykiety i opisy klimatyczne na podstawie fizycznych statystyk klastrów."""
    df = profiles_pdf.copy()
    labels = []
    descriptions = []

    for _, row in df.iterrows():
        temp = row["mean_temp"]
        amp = row["annual_temp_amplitude"]
        snow = row["snow_freq"]
        rain = row["rain_freq"]
        dew_dep = row["mean_dew_depression"]
        elev = row["elev_m"]
        thunder = row["thunder_freq"]
        wdsp = row["mean_wdsp"]

        # Klasyfikacja domenowa inspirowana reżimami klimatycznymi Köppena
        if temp < 36.0 and snow >= 0.20:
            label = "Polarny / subpolarny śnieżny"
            desc = (
                f"Bardzo niskie temperatury (śr. {temp:.1f}°F), częste opady śniegu "
                f"({snow * 100:.1f}% dni) i duża zmienność sezonowa (amplituda {amp:.1f}°F)."
            )
        elif dew_dep >= 18.0 and (elev >= 800.0 or rain < 0.15):
            label = "Suchy / pustynny i wyżynny"
            desc = (
                f"Bardzo suche powietrze (depresja punktu rosy {dew_dep:.1f}°F), niskie opady "
                f"({rain * 100:.1f}% dni, śr. {row['mean_prcp']:.3f} cala/dzień) oraz duża średnia wysokość ({elev:.0f} m n.p.m.)."
            )
        elif elev >= 1200.0:
            label = "Górski / wyżynny"
            desc = (
                f"Stacje wysokogórskie i wyżynne (śr. wys. {elev:.0f} m n.p.m.), "
                f"chłodniejsze powietrze (śr. {temp:.1f}°F) i podwyższona depresja punktu rosy ({dew_dep:.1f}°F)."
            )
        elif temp >= 68.0 and dew_dep >= 17.0 and rain < 0.16:
            label = "Gorący suchy / pustynny"
            desc = (
                f"Wysokie temperatury (śr. {temp:.1f}°F), bardzo suche powietrze "
                f"(depresja punktu rosy {dew_dep:.1f}°F) i rzadkie opady ({rain * 100:.1f}% dni)."
            )
        elif temp >= 70.0 and (rain >= 0.22 or thunder >= 0.08):
            label = "Tropikalny / subtropikalny wilgotny"
            desc = (
                f"Wysokie i stabilne temperatury (śr. {temp:.1f}°F, niska amplituda {amp:.1f}°F), "
                f"częste deszcze ({rain * 100:.1f}% dni) i burze ({thunder * 100:.1f}% dni)."
            )
        elif temp >= 65.0 and amp < 22.0:
            label = "Tropikalny / morski ciepły"
            desc = (
                f"Ciepły klimat o niewielkiej amplitudzie rocznej ({amp:.1f}°F, śr. {temp:.1f}°F) "
                f"i niskim udziale śniegu ({snow * 100:.2f}% dni)."
            )
        elif snow >= 0.12 and amp >= 35.0:
            label = "Umiarkowany chłodny kontynentalny"
            desc = (
                f"Wyraźne pory roku o wysokiej amplitudzie rocznej ({amp:.1f}°F), "
                f"chłodne zimy ze śniegiem ({snow * 100:.1f}% dni) i średniej temp. {temp:.1f}°F."
            )
        elif wdsp >= 9.0 or rain >= 0.30:
            label = "Umiarkowany morski / wietrzno-deszczowy"
            desc = (
                f"Łagodny zakres temperatur (śr. {temp:.1f}°F, amplituda {amp:.1f}°F), "
                f"częste opady deszczu ({rain * 100:.1f}% dni) i silniejszy wiatr (śr. {wdsp:.1f} kt)."
            )
        elif temp >= 52.0 and dew_dep >= 12.0:
            label = "Umiarkowany ciepły / przejściowy suchszy"
            desc = (
                f"Ciepły klimat umiarkowany/śródziemnomorski (śr. {temp:.1f}°F), "
                f"umiarkowana suchość powietrza (depresja {dew_dep:.1f}°F) i niski udział śniegu ({snow * 100:.1f}%)."
            )
        else:
            label = "Umiarkowany łagodny"
            desc = (
                f"Klimat umiarkowany o zrównoważonych warunkach (śr. {temp:.1f}°F, "
                f"amplituda {amp:.1f}°F, deszcz {rain * 100:.1f}% dni)."
            )

        labels.append(label)
        descriptions.append(desc)

    # Zapewnienie unikalności etykiet gdyby dwa klastry spełniły tę samą regułę
    seen: dict[str, int] = {}
    unique_labels = []
    for lbl in labels:
        seen[lbl] = seen.get(lbl, 0) + 1
        if labels.count(lbl) > 1:
            unique_labels.append(f"{lbl} ({seen[lbl]})")
        else:
            unique_labels.append(lbl)

    df["climate_label"] = unique_labels
    df["climate_description"] = descriptions
    return df


def compute_cluster_profiles(
    clustered_df: DataFrame, feature_cols: list[str]
) -> pd.DataFrame:
    """Oblicza profile statystyczne (średnie cech, liczności, top kraje) dla klastrów."""
    total_stations = clustered_df.count()
    agg_exprs = [F.count("*").alias("station_count")]
    for c in feature_cols:
        agg_exprs.append(F.avg(c).alias(c))
    agg_exprs.extend(
        [
            F.avg(F.abs(F.col("LAT"))).alias("mean_abs_lat"),
            F.avg("obs_days").alias("mean_obs_days"),
        ]
    )

    profiles_pdf = (
        clustered_df.groupBy("prediction")
        .agg(*agg_exprs)
        .orderBy("mean_temp")
        .toPandas()
        .rename(columns={"prediction": "cluster_id"})
    )
    profiles_pdf["station_share_pct"] = (
        profiles_pdf["station_count"] / total_stations * 100.0
    ).round(2)

    # Top 3 najczęstsze kraje w każdym klastrze (walidacja geograficzna)
    ctry_counts = (
        clustered_df.filter(F.col("CTRY").isNotNull())
        .groupBy("prediction", "CTRY")
        .count()
        .toPandas()
    )
    top_countries = {}
    for cid, grp in ctry_counts.groupby("prediction"):
        top3 = grp.sort_values("count", ascending=False).head(3)
        top_countries[int(cid)] = ", ".join(
            f"{r['CTRY']} ({int(r['count'])})" for _, r in top3.iterrows()
        )
    profiles_pdf["top_countries"] = profiles_pdf["cluster_id"].map(
        lambda cid: top_countries.get(int(cid), "brak")
    )

    # Zaokrąglenie kolumn numerycznych dla czytelności raportu
    for col in feature_cols + ["mean_abs_lat", "mean_obs_days"]:
        profiles_pdf[col] = profiles_pdf[col].round(4)

    return assign_climate_interpretations(profiles_pdf)


def plot_elbow_and_silhouette(grid_pdf: pd.DataFrame, output_path: Path) -> None:
    """Rysuje porównanie metody łokcia (WSSSE) oraz Silhouette Score dla KMeans i BisectingKMeans."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.6))

    palette = {"KMeans": "#1f77b4", "BisectingKMeans": "#ff7f0e"}
    markers = {"KMeans": "o", "BisectingKMeans": "s"}

    for algo in ["KMeans", "BisectingKMeans"]:
        sub = grid_pdf[grid_pdf["algorithm"] == algo].sort_values("k")
        ax1.plot(
            sub["k"],
            sub["training_cost"] / 1e3,
            marker=markers[algo],
            linewidth=2.3,
            markersize=7.5,
            color=palette[algo],
            label=algo,
        )
        ax2.plot(
            sub["k"],
            sub["silhouette_score"],
            marker=markers[algo],
            linewidth=2.3,
            markersize=7.5,
            color=palette[algo],
            label=algo,
        )
        for _, r in sub.iterrows():
            ax2.annotate(
                f"{r['silhouette_score']:.3f}",
                (r["k"], r["silhouette_score"]),
                textcoords="offset points",
                xytext=(0, 8 if algo == "KMeans" else -15),
                ha="center",
                fontsize=8.5,
                color=palette[algo],
            )

    ax1.set_xticks(sorted(grid_pdf["k"].unique()))
    ax1.set_title("Metoda łokcia — koszt wewnętrzny (WSSSE)", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Liczba klastrów (k)")
    ax1.set_ylabel("WSSSE / trainingCost [tys.]")
    ax1.legend(frameon=True)

    ax2.set_xticks(sorted(grid_pdf["k"].unique()))
    ax2.set_ylim(
        max(0.0, grid_pdf["silhouette_score"].min() - 0.06),
        min(1.0, grid_pdf["silhouette_score"].max() + 0.07),
    )
    ax2.set_title("Jakość podziału — Silhouette Score (wyżej = lepiej)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Liczba klastrów (k)")
    ax2.set_ylabel("Silhouette Score")
    ax2.legend(frameon=True)

    fig.suptitle(
        "Problem 2 (Grupowanie stacji klimatycznych) — Dobór liczby klastrów k = 3..8",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_cluster_profiles_heatmap(
    profiles_pdf: pd.DataFrame,
    feature_cols: list[str],
    algo_name: str,
    best_k: int,
    output_path: Path,
) -> None:
    """Rysuje mapę ciepła ustandaryzowanych profili klastrów (z-score) oraz liczności stacji."""
    sns.set_theme(style="white", context="notebook")
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(17, max(5.2, 0.9 * len(profiles_pdf) + 2.2)), gridspec_kw={"width_ratios": [3.2, 1.1]}
    )

    # Standaryzacja (z-score) po kolumnach dla porównywalnej wizualizacji cech o różnych jednostkach
    raw_mat = profiles_pdf[feature_cols].copy()
    z_mat = (raw_mat - raw_mat.mean()) / raw_mat.std().replace(0, 1.0)
    z_mat.index = [
        f"K{int(r['cluster_id'])}: {r['climate_label']}" for _, r in profiles_pdf.iterrows()
    ]
    z_mat.columns = [FEATURE_LABELS_PL.get(c, c) for c in feature_cols]

    # Tekst adnotacji: rzeczywiste wartości średnie (w czytelnej skali)
    annot_mat = pd.DataFrame(index=z_mat.index, columns=z_mat.columns, dtype=object)
    for idx_i, (_, row) in enumerate(profiles_pdf.iterrows()):
        for col_j, c in enumerate(feature_cols):
            val = row[c]
            if c.endswith("_freq"):
                annot_mat.iloc[idx_i, col_j] = f"{val * 100:.1f}%"
            elif c == "elev_m":
                annot_mat.iloc[idx_i, col_j] = f"{val:.0f}m"
            elif c == "mean_prcp":
                annot_mat.iloc[idx_i, col_j] = f"{val:.3f}"
            else:
                annot_mat.iloc[idx_i, col_j] = f"{val:.1f}"

    sns.heatmap(
        z_mat,
        annot=annot_mat,
        fmt="",
        cmap="coolwarm",
        center=0.0,
        vmin=-2.0,
        vmax=2.0,
        linewidths=0.6,
        cbar_kws={"shrink": 0.85, "label": "Odchylenie od średniej klastrów (z-score)"},
        annot_kws={"size": 8.5},
        ax=ax1,
    )
    ax1.set_title(
        f"Profile klimatyczne klastrów ({algo_name}, k={best_k})\n(wartości w komórkach = średnie rzeczywiste)",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    ax1.set_xticklabels(ax1.get_xticklabels(), rotation=35, ha="right")
    ax1.set_yticklabels(ax1.get_yticklabels(), rotation=0)

    # Panel boczny: liczność stacji w klastrach
    sns.set_theme(style="whitegrid", context="notebook")
    y_pos = np.arange(len(profiles_pdf))
    bars = ax2.barh(
        y_pos,
        profiles_pdf["station_count"],
        color=sns.color_palette("tab10", len(profiles_pdf)),
        alpha=0.88,
    )
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([f"K{int(c)}" for c in profiles_pdf["cluster_id"]])
    ax2.invert_yaxis()
    for bar, (_, r) in zip(bars, profiles_pdf.iterrows()):
        ax2.text(
            bar.get_width() + profiles_pdf["station_count"].max() * 0.02,
            bar.get_y() + bar.get_height() / 2.0,
            f"{int(r['station_count']):,} ({r['station_share_pct']:.1f}%)".replace(",", " "),
            va="center",
            fontsize=9,
        )
    ax2.set_xlim(0, profiles_pdf["station_count"].max() * 1.42)
    ax2.set_title("Liczba stacji w klastrach", fontsize=11.5, fontweight="bold", pad=12)
    ax2.set_xlabel("Liczba stacji")

    plt.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_climate_world_map(
    stations_geo_pdf: pd.DataFrame,
    profiles_pdf: pd.DataFrame,
    algo_name: str,
    best_k: int,
    output_path: Path,
) -> None:
    """Rysuje mapę świata stacji pogodowych pokolorowaną wg odkrytych stref klimatycznych."""
    sns.set_theme(style="whitegrid", context="notebook")
    fig, ax = plt.subplots(figsize=(16, 8.2))

    label_map = {
        int(r["cluster_id"]): f"K{int(r['cluster_id'])}: {r['climate_label']} ({int(r['station_count'])})"
        for _, r in profiles_pdf.iterrows()
    }
    ordered_ids = [int(c) for c in profiles_pdf["cluster_id"]]
    palette = sns.color_palette("tab10", len(ordered_ids))

    for cid, color in zip(ordered_ids, palette):
        sub = stations_geo_pdf[stations_geo_pdf["prediction"] == cid]
        ax.scatter(
            sub["LON"],
            sub["LAT"],
            s=9,
            alpha=0.68,
            color=color,
            edgecolors="none",
            label=label_map[cid],
        )

    ax.axhline(0.0, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
    ax.axhline(23.5, color="gray", linestyle=":", linewidth=0.7, alpha=0.5)
    ax.axhline(-23.5, color="gray", linestyle=":", linewidth=0.7, alpha=0.5)
    ax.set_xlim(-180, 180)
    ax.set_ylim(-90, 90)
    ax.set_xlabel("Długość geograficzna (LON) [°]", fontsize=10.5)
    ax.set_ylabel("Szerokość geograficzna (LAT) [°]", fontsize=10.5)
    ax.set_title(
        f"Walidacja geograficzna klastrów klimatycznych ({algo_name}, k={best_k}, N={len(stations_geo_pdf):,} stacji)\n"
        "Uwaga: współrzędne LAT/LON NIE były używane podczas grupowania",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.legend(
        title="Odkryte klastry klimatyczne",
        loc="lower left",
        fontsize=9,
        markerscale=2.5,
        frameon=True,
        facecolor="white",
        framealpha=0.92,
    )
    plt.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Problem 2 (Wariant A): Grupowanie stref klimatycznych stacji w PySpark ML."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Ścieżka do centralnego pliku konfiguracyjnego YAML.",
    )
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
    imputer_strategy = str(clu_cfg.get("imputer_strategy", "median"))
    k_values = [int(k) for k in clu_cfg.get("k_values", [3, 4, 5, 6, 7, 8])]
    km_cfg = clu_cfg.get("kmeans", {})
    bkm_cfg = clu_cfg.get("bisecting_kmeans", {})

    if not input_path.exists():
        raise FileNotFoundError(f"Nie znaleziono oczyszczonego zbioru Parquet: {input_path}")

    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    kmeans_model_path.parent.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    spark = create_spark_session(config=cfg, app_name="GSOD_05_Problem2_Clustering")

    stations_df: DataFrame | None = None

    try:
        logger.info("Wczytywanie oczyszczonego zbioru z: %s", input_path)
        df_clean = spark.read.parquet(str(input_path))

        # 1. Agregacja 42.49 mln obserwacji do profili stacji + .cache()
        stations_raw, total_stations, kept_stations = aggregate_station_profiles(
            df_clean, min_station_days=min_days, min_active_months=min_months
        )
        stations_df = stations_raw.cache()
        stations_count = stations_df.count()
        logger.info("Utrwalono profile stacji w pamięci (.cache()): %d stacji.", stations_count)

        # Zapis zagregowanych profili stacji do Parquet (do ewentualnej dalszej analizy)
        stations_df.coalesce(1).write.mode("overwrite").parquet(str(profiles_parquet))
        logger.info("Zapisano profile klimatyczne stacji do: %s", profiles_parquet)

        evaluator = ClusteringEvaluator(
            predictionCol="prediction",
            featuresCol="features",
            metricName="silhouette",
            distanceMeasure="squaredEuclidean",
        )

        # 2. Pętla eksperymentów dla obu algorytmów (KMeans i BisectingKMeans) dla k = 3..8
        grid_results: list[dict[str, Any]] = []
        best_kmeans: dict[str, Any] = {"silhouette": -1.0, "model": None, "k": None}
        best_bisecting: dict[str, Any] = {"silhouette": -1.0, "model": None, "k": None}

        for k in k_values:
            # --- Algorytm A: KMeans ---
            t_k = time.perf_counter()
            km_est = KMeans(
                k=k,
                seed=seed,
                maxIter=int(km_cfg.get("max_iter", 50)),
                initMode=str(km_cfg.get("init_mode", "k-means||")),
                featuresCol="features",
                predictionCol="prediction",
            )
            km_pipe = build_clustering_pipeline(
                feature_cols=feature_cols,
                estimator=km_est,
                imputer_strategy=imputer_strategy,
            )
            km_model = km_pipe.fit(stations_df)
            km_preds = km_model.transform(stations_df)
            km_sil = float(evaluator.evaluate(km_preds))
            km_cost = float(km_model.stages[-1].summary.trainingCost)
            km_sizes = [int(x) for x in km_model.stages[-1].summary.clusterSizes]
            km_sec = round(time.perf_counter() - t_k, 2)

            logger.info(
                "KMeans (k=%d): Silhouette=%.4f, WSSSE=%.1f, min/max klaster=%d/%d (%.2f s)",
                k,
                km_sil,
                km_cost,
                min(km_sizes),
                max(km_sizes),
                km_sec,
            )
            grid_results.append(
                {
                    "algorithm": "KMeans",
                    "k": k,
                    "silhouette_score": round(km_sil, 6),
                    "training_cost": round(km_cost, 2),
                    "min_cluster_size": min(km_sizes),
                    "max_cluster_size": max(km_sizes),
                    "cluster_sizes": km_sizes,
                    "fit_time_seconds": km_sec,
                }
            )
            if km_sil > best_kmeans["silhouette"]:
                best_kmeans = {
                    "silhouette": km_sil,
                    "training_cost": km_cost,
                    "k": k,
                    "model": km_model,
                    "preds": km_preds,
                }

            # --- Algorytm B: BisectingKMeans ---
            t_b = time.perf_counter()
            bkm_est = BisectingKMeans(
                k=k,
                seed=seed,
                maxIter=int(bkm_cfg.get("max_iter", 50)),
                minDivisibleClusterSize=float(bkm_cfg.get("min_divisible_cluster_size", 1.0)),
                featuresCol="features",
                predictionCol="prediction",
            )
            bkm_pipe = build_clustering_pipeline(
                feature_cols=feature_cols,
                estimator=bkm_est,
                imputer_strategy=imputer_strategy,
            )
            bkm_model = bkm_pipe.fit(stations_df)
            bkm_preds = bkm_model.transform(stations_df)
            bkm_sil = float(evaluator.evaluate(bkm_preds))
            bkm_cost = float(bkm_model.stages[-1].summary.trainingCost)
            bkm_sizes = [int(x) for x in bkm_model.stages[-1].summary.clusterSizes]
            bkm_sec = round(time.perf_counter() - t_b, 2)

            logger.info(
                "BisectingKMeans (k=%d): Silhouette=%.4f, WSSSE=%.1f, min/max klaster=%d/%d (%.2f s)",
                k,
                bkm_sil,
                bkm_cost,
                min(bkm_sizes),
                max(bkm_sizes),
                bkm_sec,
            )
            grid_results.append(
                {
                    "algorithm": "BisectingKMeans",
                    "k": k,
                    "silhouette_score": round(bkm_sil, 6),
                    "training_cost": round(bkm_cost, 2),
                    "min_cluster_size": min(bkm_sizes),
                    "max_cluster_size": max(bkm_sizes),
                    "cluster_sizes": bkm_sizes,
                    "fit_time_seconds": bkm_sec,
                }
            )
            if bkm_sil > best_bisecting["silhouette"]:
                best_bisecting = {
                    "silhouette": bkm_sil,
                    "training_cost": bkm_cost,
                    "k": k,
                    "model": bkm_model,
                    "preds": bkm_preds,
                }

        # 3. Zapis najlepszych modeli KMeans i BisectingKMeans + weryfikacja ponownego odczytu
        best_kmeans["model"].write().overwrite().save(str(kmeans_model_path))
        best_bisecting["model"].write().overwrite().save(str(bisecting_model_path))
        logger.info(
            "Zapisano najlepsze modele: KMeans (k=%d) -> %s, BisectingKMeans (k=%d) -> %s",
            best_kmeans["k"],
            kmeans_model_path,
            best_bisecting["k"],
            bisecting_model_path,
        )

        reloaded_km = PipelineModel.load(str(kmeans_model_path))
        reloaded_bkm = PipelineModel.load(str(bisecting_model_path))
        sample_5 = stations_df.limit(5)
        km_reload_ok = reloaded_km.transform(sample_5).count() == 5
        bkm_reload_ok = reloaded_bkm.transform(sample_5).count() == 5
        if not (km_reload_ok and bkm_reload_ok):
            raise AssertionError("Błąd weryfikacji ponownego wczytania modeli Problem 2!")
        logger.info("Ponowne wczytanie obu PipelineModel zweryfikowane pomyślnie.")

        # 4. Wybór zwycięzcy oraz generacja profili klimatycznych (dla obu najlepszych modeli)
        winner_algo = (
            "KMeans"
            if best_kmeans["silhouette"] >= best_bisecting["silhouette"]
            else "BisectingKMeans"
        )
        winner_bundle = best_kmeans if winner_algo == "KMeans" else best_bisecting

        km_profiles_pdf = compute_cluster_profiles(best_kmeans["preds"], feature_cols)
        bkm_profiles_pdf = compute_cluster_profiles(best_bisecting["preds"], feature_cols)
        winner_profiles_pdf = (
            km_profiles_pdf if winner_algo == "KMeans" else bkm_profiles_pdf
        )

        # Mała tabela (kilkanaście tys. stacji × 3 kolumny) do mapy świata
        stations_geo_pdf = (
            winner_bundle["preds"]
            .filter(F.col("LAT").isNotNull() & F.col("LON").isNotNull())
            .select("LAT", "LON", "prediction")
            .toPandas()
        )

        # 5. Zapis tabel CSV i wykresów
        grid_pdf = pd.DataFrame(grid_results)
        grid_csv = reports_dir / "problem2_grid_comparison.csv"
        profiles_csv = reports_dir / "problem2_cluster_profiles.csv"
        grid_pdf.drop(columns=["cluster_sizes"]).to_csv(grid_csv, index=False)
        winner_profiles_pdf.to_csv(profiles_csv, index=False)

        fig_elbow = figures_dir / "08_problem2_elbow_silhouette.png"
        fig_profiles = figures_dir / "09_problem2_cluster_profiles.png"
        fig_map = figures_dir / "10_problem2_climate_world_map.png"

        plot_elbow_and_silhouette(grid_pdf, output_path=fig_elbow)
        plot_cluster_profiles_heatmap(
            winner_profiles_pdf,
            feature_cols=feature_cols,
            algo_name=winner_algo,
            best_k=int(winner_bundle["k"]),
            output_path=fig_profiles,
        )
        plot_climate_world_map(
            stations_geo_pdf,
            winner_profiles_pdf,
            algo_name=winner_algo,
            best_k=int(winner_bundle["k"]),
            output_path=fig_map,
        )

        # 6. Eksport kompletnego raportu JSON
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
                "stages": ["Imputer(median)", "VectorAssembler", "StandardScaler(withMean=False, withStd=True)"],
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
            "Problem 2 zakończony pomyślnie w %.2f s! Zwycięzca wg Silhouette: %s (k=%d, sil=%.4f)",
            elapsed,
            winner_algo,
            int(winner_bundle["k"]),
            float(winner_bundle["silhouette"]),
        )
        logger.info("Raport metryk zapisany w: %s", metrics_json_path)

    finally:
        if stations_df is not None:
            stations_df.unpersist(blocking=True)
            logger.info("Zwolniono cache profili stacji (stations_df.unpersist()).")
        spark.stop()
        logger.info("Sesja SparkSession została poprawnie zamknięta.")


if __name__ == "__main__":
    main()
