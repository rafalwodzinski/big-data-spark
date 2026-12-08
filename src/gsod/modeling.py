"""Moduł trenowania, strojenia hiperparametrów oraz profilowania klastrów klimatycznych.

Enkapsuluje logikę uczenia modeli dla obu problemów:
- **Problem 1:** ``train_and_tune_logistic_regression`` oraz ``train_and_tune_gbt``
  z ``TrainValidationSplit`` + ``ParamGridBuilder``,
- **Problem 2:** ``run_clustering_grid_search`` (``KMeans`` vs ``BisectingKMeans``)
  oraz ``compute_cluster_profiles`` / ``assign_climate_interpretations``.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import pandas as pd
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.classification import GBTClassifier, LogisticRegression
from pyspark.ml.clustering import BisectingKMeans, KMeans
from pyspark.ml.evaluation import BinaryClassificationEvaluator, ClusteringEvaluator
from pyspark.ml.tuning import ParamGridBuilder, TrainValidationSplit
from pyspark.sql import DataFrame, functions as F

from src.gsod.evaluation import extract_tvs_trials
from src.gsod.features import (
    build_classification_preprocessing_stages,
    build_clustering_pipeline,
)

logger = logging.getLogger(__name__)


# =============================================================================
# Problem 1: Strojenie i trenowanie klasyfikatorów (LR oraz GBT)
# =============================================================================


def train_and_tune_logistic_regression(
    train_df: DataFrame,
    cls_cfg: dict[str, Any],
    val_train_ratio: float,
    parallelism: int,
    seed: int,
) -> tuple[PipelineModel, list[dict[str, Any]], float]:
    """Trenuje i stroi potok LogisticRegression w TrainValidationSplit."""
    t0 = time.perf_counter()
    selection_metric = str(cls_cfg.get("selection_metric", "areaUnderPR"))
    use_weights = bool(cls_cfg.get("use_class_weights", True))

    stages, feat_col = build_classification_preprocessing_stages(
        numeric_cols=list(cls_cfg["numeric_features"]),
        cyclical_cols=list(cls_cfg["cyclical_features"]),
        categorical_cols=list(cls_cfg["categorical_features"]),
        imputer_strategy=str(cls_cfg.get("imputer_strategy", "median")),
        imputer_rel_error=float(cls_cfg.get("imputer_relative_error", 0.01)),
        include_scaler=True,
    )
    lr_est = LogisticRegression(
        labelCol="label",
        featuresCol=feat_col,
        weightCol="class_weight" if use_weights else None,
    )
    pipeline = Pipeline(stages=stages + [lr_est])

    grid_cfg = cls_cfg["logistic_regression"]
    param_grid = (
        ParamGridBuilder()
        .addGrid(lr_est.regParam, [float(x) for x in grid_cfg["reg_param"]])
        .addGrid(lr_est.elasticNetParam, [float(x) for x in grid_cfg["elastic_net_param"]])
        .addGrid(lr_est.maxIter, [int(x) for x in grid_cfg["max_iter"]])
        .build()
    )
    logger.info("Strojenie LogisticRegression: %d konfiguracji w siatce...", len(param_grid))

    evaluator = BinaryClassificationEvaluator(
        labelCol="label", rawPredictionCol="rawPrediction", metricName=selection_metric
    )
    tvs = TrainValidationSplit(
        estimator=pipeline,
        estimatorParamMaps=param_grid,
        evaluator=evaluator,
        trainRatio=val_train_ratio,
        parallelism=parallelism,
        seed=seed,
    )
    tvs_model = tvs.fit(train_df)
    elapsed = round(time.perf_counter() - t0, 2)
    trials = extract_tvs_trials(tvs_model, param_grid, selection_metric)
    return tvs_model.bestModel, trials, elapsed


def train_and_tune_gbt(
    train_df: DataFrame,
    cls_cfg: dict[str, Any],
    val_train_ratio: float,
    seed: int,
) -> tuple[PipelineModel, list[dict[str, Any]], float]:
    """Trenuje i stroi potok GBTClassifier w TrainValidationSplit."""
    t0 = time.perf_counter()
    selection_metric = str(cls_cfg.get("selection_metric", "areaUnderPR"))
    use_weights = bool(cls_cfg.get("use_class_weights", True))

    stages, feat_col = build_classification_preprocessing_stages(
        numeric_cols=list(cls_cfg["numeric_features"]),
        cyclical_cols=list(cls_cfg["cyclical_features"]),
        categorical_cols=list(cls_cfg["categorical_features"]),
        imputer_strategy=str(cls_cfg.get("imputer_strategy", "median")),
        imputer_rel_error=float(cls_cfg.get("imputer_relative_error", 0.01)),
        include_scaler=False,  # Modele drzewiaste są niezmiennicze względem skalowania
    )
    grid_cfg = cls_cfg["gbt"]
    gbt_est = GBTClassifier(
        labelCol="label",
        featuresCol=feat_col,
        weightCol="class_weight" if use_weights else None,
        maxBins=int(grid_cfg.get("max_bins", 32)),
        subsamplingRate=float(grid_cfg.get("subsampling_rate", 0.8)),
        cacheNodeIds=True,
        seed=seed,
    )
    pipeline = Pipeline(stages=stages + [gbt_est])

    param_grid = (
        ParamGridBuilder()
        .addGrid(gbt_est.maxIter, [int(x) for x in grid_cfg["max_iter"]])
        .addGrid(gbt_est.maxDepth, [int(x) for x in grid_cfg["max_depth"]])
        .addGrid(gbt_est.stepSize, [float(x) for x in grid_cfg["step_size"]])
        .build()
    )
    logger.info("Strojenie GBTClassifier: %d konfiguracji w siatce...", len(param_grid))

    evaluator = BinaryClassificationEvaluator(
        labelCol="label", rawPredictionCol="rawPrediction", metricName=selection_metric
    )
    tvs = TrainValidationSplit(
        estimator=pipeline,
        estimatorParamMaps=param_grid,
        evaluator=evaluator,
        trainRatio=val_train_ratio,
        parallelism=1,  # Bezpieczne zarządzanie stertą JVM przy równoległej budowie drzew
        seed=seed,
    )
    tvs_model = tvs.fit(train_df)
    elapsed = round(time.perf_counter() - t0, 2)
    trials = extract_tvs_trials(tvs_model, param_grid, selection_metric)
    return tvs_model.bestModel, trials, elapsed


# =============================================================================
# Problem 2: Grupowanie stacji (KMeans vs BisectingKMeans) i profile klimatyczne
# =============================================================================


def run_clustering_grid_search(
    stations_df: DataFrame,
    clu_cfg: dict[str, Any],
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """Trenuje i porównuje KMeans oraz BisectingKMeans dla siatki wartości k."""
    feature_cols = list(clu_cfg["feature_columns"])
    imputer_strategy = str(clu_cfg.get("imputer_strategy", "median"))
    k_values = [int(k) for k in clu_cfg.get("k_values", [3, 4, 5, 6, 7, 8])]
    km_cfg = clu_cfg.get("kmeans", {})
    bkm_cfg = clu_cfg.get("bisecting_kmeans", {})

    evaluator = ClusteringEvaluator(
        predictionCol="prediction",
        featuresCol="features",
        metricName="silhouette",
        distanceMeasure="squaredEuclidean",
    )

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
        km_model = build_clustering_pipeline(feature_cols, km_est, imputer_strategy).fit(
            stations_df
        )
        km_preds = km_model.transform(stations_df)
        km_sil = float(evaluator.evaluate(km_preds))
        km_cost = float(km_model.stages[-1].summary.trainingCost)
        km_sizes = [int(x) for x in km_model.stages[-1].summary.clusterSizes]
        km_sec = round(time.perf_counter() - t_k, 2)

        logger.info(
            "KMeans (k=%d): Silhouette=%.4f, WSSSE=%.1f, min/max=%d/%d (%.2f s)",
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
        bkm_model = build_clustering_pipeline(feature_cols, bkm_est, imputer_strategy).fit(
            stations_df
        )
        bkm_preds = bkm_model.transform(stations_df)
        bkm_sil = float(evaluator.evaluate(bkm_preds))
        bkm_cost = float(bkm_model.stages[-1].summary.trainingCost)
        bkm_sizes = [int(x) for x in bkm_model.stages[-1].summary.clusterSizes]
        bkm_sec = round(time.perf_counter() - t_b, 2)

        logger.info(
            "BisectingKMeans (k=%d): Silhouette=%.4f, WSSSE=%.1f, min/max=%d/%d (%.2f s)",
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

    return grid_results, best_kmeans, best_bisecting


def assign_climate_interpretations(profiles_pdf: pd.DataFrame) -> pd.DataFrame:
    """Nadaje etykiety i opisy klimatyczne na podstawie fizycznych statystyk klastrów."""
    df = profiles_pdf.copy()
    labels: list[str] = []
    descriptions: list[str] = []

    for _, row in df.iterrows():
        temp = row["mean_temp"]
        amp = row["annual_temp_amplitude"]
        snow = row["snow_freq"]
        rain = row["rain_freq"]
        dew_dep = row["mean_dew_depression"]
        elev = row["elev_m"]
        thunder = row["thunder_freq"]
        wdsp = row["mean_wdsp"]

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

    seen: dict[str, int] = {}
    unique_labels = []
    for lbl in labels:
        seen[lbl] = seen.get(lbl, 0) + 1
        unique_labels.append(f"{lbl} ({seen[lbl]})" if labels.count(lbl) > 1 else lbl)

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

    for col in feature_cols + ["mean_abs_lat", "mean_obs_days"]:
        profiles_pdf[col] = profiles_pdf[col].round(4)

    return assign_climate_interpretations(profiles_pdf)
