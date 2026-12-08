"""Moduł ewaluacji modeli, krzywych ROC/PR oraz weryfikacji powtarzalności.

Wszystkie agregacje ewaluacyjne (``BinaryClassificationEvaluator``, macierz pomyłek,
100-progowe krzywe ROC i Precision-Recall oraz ``ClusteringEvaluator``) wykonywane
są rozproszono w Sparku.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.functions import vector_to_array
from pyspark.sql import DataFrame, functions as F


def evaluate_binary_predictions(predictions: DataFrame) -> dict[str, Any]:
    """Oblicza komplet miar klasyfikacji binarnej oraz macierz pomyłek."""
    roc_eval = BinaryClassificationEvaluator(
        labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderROC"
    )
    pr_eval = BinaryClassificationEvaluator(
        labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderPR"
    )

    roc_auc = float(roc_eval.evaluate(predictions))
    pr_auc = float(pr_eval.evaluate(predictions))

    cm_rows = predictions.groupBy("label", "prediction").count().collect()
    cm = {(int(r["label"]), int(r["prediction"])): int(r["count"]) for r in cm_rows}
    tn = cm.get((0, 0), 0)
    fp = cm.get((0, 1), 0)
    fn = cm.get((1, 0), 0)
    tp = cm.get((1, 1), 0)
    total = tn + fp + fn + tp

    accuracy = (tp + tn) / total if total > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    balanced_accuracy = 0.5 * (recall + specificity)

    return {
        "roc_auc": round(roc_auc, 6),
        "pr_auc": round(pr_auc, 6),
        "accuracy": round(accuracy, 6),
        "balanced_accuracy": round(balanced_accuracy, 6),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1_score": round(f1, 6),
        "specificity": round(specificity, 6),
        "confusion_matrix": {
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
            "total": total,
        },
    }


def compute_roc_pr_curve_points(
    predictions: DataFrame, num_bins: int = 100
) -> pd.DataFrame:
    """Oblicza punkty krzywych ROC i Precision-Recall rozproszono w Sparku.

    Kwantyzuje prawdopodobieństwo klasy pozytywnej ``P(y=1)`` do ``num_bins``
    kubełków i agreguje zliczenia klas (do drivera trafia maks. 101 wierszy).
    """
    prob_pos = vector_to_array(F.col("probability")).getItem(1)
    bucketed = (
        predictions.select(
            F.col("label").cast("int").alias("label"),
            F.least(
                F.lit(num_bins),
                F.greatest(F.lit(0), F.round(prob_pos * F.lit(num_bins)).cast("int")),
            ).alias("prob_bin"),
        )
        .groupBy("prob_bin")
        .agg(
            F.sum(F.when(F.col("label") == 1, 1).otherwise(0)).alias("pos"),
            F.sum(F.when(F.col("label") == 0, 1).otherwise(0)).alias("neg"),
        )
        .orderBy(F.desc("prob_bin"))
        .toPandas()
    )

    total_pos = int(bucketed["pos"].sum())
    total_neg = int(bucketed["neg"].sum())

    bucketed["tp"] = bucketed["pos"].cumsum()
    bucketed["fp"] = bucketed["neg"].cumsum()
    bucketed["threshold"] = bucketed["prob_bin"] / float(num_bins)
    bucketed["tpr"] = bucketed["tp"] / float(total_pos) if total_pos > 0 else 0.0
    bucketed["fpr"] = bucketed["fp"] / float(total_neg) if total_neg > 0 else 0.0
    bucketed["precision"] = np.where(
        (bucketed["tp"] + bucketed["fp"]) > 0,
        bucketed["tp"] / (bucketed["tp"] + bucketed["fp"]),
        1.0,
    )
    bucketed["recall"] = bucketed["tpr"]

    start_row = pd.DataFrame(
        [
            {
                "prob_bin": num_bins + 1,
                "pos": 0,
                "neg": 0,
                "tp": 0,
                "fp": 0,
                "threshold": 1.01,
                "tpr": 0.0,
                "fpr": 0.0,
                "precision": 1.0,
                "recall": 0.0,
            }
        ]
    )
    return pd.concat([start_row, bucketed], ignore_index=True)


def extract_tvs_trials(
    tvs_model: Any, param_grid: list[dict[Any, Any]], metric_name: str
) -> list[dict[str, Any]]:
    """Zwraca posortowaną listę wszystkich konfiguracji ocenionych w TrainValidationSplit."""
    trials = []
    for idx, (param_map, score) in enumerate(
        zip(param_grid, tvs_model.validationMetrics), start=1
    ):
        clean_params = {param.name: val for param, val in param_map.items()}
        trials.append(
            {
                "config_id": idx,
                "params": clean_params,
                f"val_{metric_name}": round(float(score), 6),
            }
        )
    trials.sort(key=lambda item: item[f"val_{metric_name}"], reverse=True)
    return trials


def verify_metric_match(
    saved: dict[str, Any],
    reproduced: dict[str, Any],
    keys: list[str],
    tol: float = 1e-4,
) -> dict[str, Any]:
    """Porównuje metryki zapisane i odtworzone, weryfikując tolerancję numeryczną."""
    checks = {}
    all_ok = True
    for k in keys:
        v_saved = float(saved[k])
        v_repr = float(reproduced[k])
        diff = abs(v_saved - v_repr)
        ok = diff <= tol
        if not ok:
            all_ok = False
        checks[k] = {
            "saved": round(v_saved, 6),
            "reproduced": round(v_repr, 6),
            "abs_diff": round(diff, 8),
            "passed": ok,
        }
    return {"passed": all_ok, "tolerance": tol, "details": checks}
