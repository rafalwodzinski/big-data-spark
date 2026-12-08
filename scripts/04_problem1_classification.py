"""Skrypt Etapu 04 (Problem 1): Klasyfikacja opadów deszczu (is_rain) — LR vs GBT."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pyspark import StorageLevel  # noqa: E402
from pyspark.ml import PipelineModel  # noqa: E402
from pyspark.sql import DataFrame, functions as F  # noqa: E402

from src.gsod.evaluation import evaluate_binary_predictions  # noqa: E402
from src.gsod.features import (  # noqa: E402
    add_stateless_domain_features,
    compute_train_class_weights,
    extract_feature_names_from_predictions,
)
from src.gsod.modeling import train_and_tune_gbt, train_and_tune_logistic_regression  # noqa: E402
from src.gsod.spark_session import create_spark_session, load_config, resolve_path  # noqa: E402
from src.gsod.visualization import plot_feature_importances, plot_model_comparison  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("04_problem1_classification")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Problem 1: Klasyfikacja wystąpienia opadu deszczu (is_rain) w PySpark ML."
    )
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    parser.add_argument(
        "--sample-fraction",
        type=float,
        default=1.0,
        help="Ułamek danych do szybkiego testu (domyślnie 1.0 = pełny zbiór 42,49 mln).",
    )
    parser.add_argument(
        "--dry-output-dir",
        type=str,
        default=None,
        help="Opcjonalny katalog tymczasowy na modele/raporty (nie nadpisuje finalnych artefaktów).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    seed = int(cfg["project"]["random_seed"])
    paths_cfg = cfg["paths"]
    split_cfg = cfg["split"]
    ml_cfg = cfg["ml"]
    cls_cfg = ml_cfg["classification"]

    input_path = resolve_path(paths_cfg["clean_parquet"])
    if args.dry_output_dir:
        dry_root = Path(args.dry_output_dir)
        lr_model_path = dry_root / "models" / "problem1_lr"
        tree_model_path = dry_root / "models" / "problem1_tree"
        reports_dir = dry_root / "reports"
        figures_dir = reports_dir / "figures"
        metrics_json_path = reports_dir / "problem1_metrics.json"
    else:
        lr_model_path = resolve_path(paths_cfg["problem1_lr_model"])
        tree_model_path = resolve_path(paths_cfg["problem1_tree_model"])
        reports_dir = resolve_path(paths_cfg["reports_dir"])
        figures_dir = resolve_path(paths_cfg["figures_dir"])
        metrics_json_path = resolve_path(paths_cfg["problem1_metrics_json"])

    target_col = str(cls_cfg["target_column"])
    excluded_leakage = list(cls_cfg["excluded_leakage_columns"])
    numeric_features = list(cls_cfg["numeric_features"])
    cyclical_features = list(cls_cfg["cyclical_features"])
    categorical_features = list(cls_cfg["categorical_features"])
    use_class_weights = bool(cls_cfg.get("use_class_weights", True))
    selection_metric = str(cls_cfg.get("selection_metric", "areaUnderPR"))
    train_end_year = int(split_cfg["train_end_year"])
    val_train_ratio = float(ml_cfg.get("validation_train_ratio", 0.80))
    parallelism = int(ml_cfg.get("parallelism", 1))
    shuffle_partitions = int(cfg["spark"].get("shuffle_partitions", 64))

    if not input_path.exists():
        raise FileNotFoundError(f"Nie znaleziono zbioru wejściowego: {input_path}")

    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    lr_model_path.parent.mkdir(parents=True, exist_ok=True)

    t_total_start = time.perf_counter()
    spark = create_spark_session(config=cfg, app_name="GSOD_04_Problem1_Classification")
    train_cached: DataFrame | None = None

    try:
        df = spark.read.parquet(str(input_path))
        if 0.0 < args.sample_fraction < 1.0:
            logger.warning("TRYB PRÓBKI (--sample-fraction=%.4f)", args.sample_fraction)
            df = df.sample(withReplacement=False, fraction=args.sample_fraction, seed=seed)

        # 1. Wykluczenie kolumn target leakage + bezstanowa inżynieria cech
        leakage_present = [c for c in excluded_leakage if c in df.columns]
        df_featured = add_stateless_domain_features(df.drop(*leakage_present), target_col=target_col)
        model_cols = ["year", "label"] + numeric_features + cyclical_features + categorical_features
        df_selected = df_featured.select(*model_cols).filter(F.col("label").isNotNull())

        # 2. Podział czasowy PRZED jakimkolwiek uczeniem transformatorów i wag klas
        train_raw = df_selected.filter(F.col("year") <= F.lit(train_end_year)).drop("year")
        test_df = df_selected.filter(F.col("year") > F.lit(train_end_year)).drop("year")

        if use_class_weights:
            train_weighted, weight_info = compute_train_class_weights(train_raw)
        else:
            train_weighted = train_raw.withColumn("class_weight", F.lit(1.0))
            weight_info = {"use_class_weights": False}

        # 3. Utrwalenie wyłącznie zbioru treningowego w 64 partycjach roboczych
        train_cached = train_weighted.repartition(shuffle_partitions).persist(
            StorageLevel.MEMORY_AND_DISK
        )
        n_train = train_cached.count()
        n_test = test_df.count()
        logger.info("Podział czasowy: train=%d, test=%d", n_train, n_test)

        # 4. Model A: LogisticRegression
        best_lr_pipeline, lr_trials, lr_sec = train_and_tune_logistic_regression(
            train_cached, cls_cfg, val_train_ratio, parallelism, seed
        )
        lr_preds = best_lr_pipeline.transform(test_df)
        lr_metrics = evaluate_binary_predictions(lr_preds)
        feature_names_lr = extract_feature_names_from_predictions(lr_preds, "raw_features")
        lr_coefs = sorted(
            [
                {"feature": name, "coefficient": round(float(val), 6)}
                for name, val in zip(feature_names_lr, best_lr_pipeline.stages[-1].coefficients.toArray())
            ],
            key=lambda x: abs(x["coefficient"]),
            reverse=True,
        )
        best_lr_pipeline.write().overwrite().save(str(lr_model_path))

        # 5. Model B: GBTClassifier
        best_gbt_pipeline, gbt_trials, gbt_sec = train_and_tune_gbt(
            train_cached, cls_cfg, val_train_ratio, seed
        )
        gbt_preds = best_gbt_pipeline.transform(test_df)
        gbt_metrics = evaluate_binary_predictions(gbt_preds)
        feature_names_gbt = extract_feature_names_from_predictions(gbt_preds, "raw_features")
        gbt_importances = sorted(
            [
                {"feature": name, "importance": round(float(val), 6)}
                for name, val in zip(
                    feature_names_gbt, best_gbt_pipeline.stages[-1].featureImportances.toArray()
                )
            ],
            key=lambda x: x["importance"],
            reverse=True,
        )
        best_gbt_pipeline.write().overwrite().save(str(tree_model_path))

        # 6. Weryfikacja ponownego wczytania obu PipelineModel z dysku
        sample_5 = test_df.limit(5)
        lr_reload_ok = PipelineModel.load(str(lr_model_path)).transform(sample_5).count() == 5
        gbt_reload_ok = PipelineModel.load(str(tree_model_path)).transform(sample_5).count() == 5
        if not (lr_reload_ok and gbt_reload_ok):
            raise AssertionError("Błąd weryfikacji ponownego wczytania modeli Problem 1!")

        # 7. Zapis wykresów, tabeli CSV i raportu JSON
        winner = "GBTClassifier" if gbt_metrics["pr_auc"] >= lr_metrics["pr_auc"] else "LogisticRegression"
        fig_comp = figures_dir / "06_problem1_model_comparison.pdf"
        fig_imp = figures_dir / "07_problem1_feature_importance.pdf"
        plot_model_comparison(lr_metrics, gbt_metrics, output_path=fig_comp)
        plot_feature_importances(lr_coefs, gbt_importances, output_path=fig_imp)

        comparison_csv = reports_dir / "problem1_model_comparison.csv"
        pd.DataFrame(
            [
                {
                    "model": name,
                    "roc_auc": m["roc_auc"],
                    "pr_auc": m["pr_auc"],
                    "f1_score": m["f1_score"],
                    "precision": m["precision"],
                    "recall": m["recall"],
                    "accuracy": m["accuracy"],
                    "balanced_accuracy": m["balanced_accuracy"],
                    "tn": m["confusion_matrix"]["tn"],
                    "fp": m["confusion_matrix"]["fp"],
                    "fn": m["confusion_matrix"]["fn"],
                    "tp": m["confusion_matrix"]["tp"],
                    "tuning_time_s": sec,
                    "best_params": json.dumps(best_cfg, ensure_ascii=False),
                }
                for name, m, sec, best_cfg in [
                    ("LogisticRegression", lr_metrics, lr_sec, lr_trials[0]["params"]),
                    ("GBTClassifier", gbt_metrics, gbt_sec, gbt_trials[0]["params"]),
                ]
            ]
        ).to_csv(comparison_csv, index=False)

        elapsed_total = round(time.perf_counter() - t_total_start, 2)
        report: dict[str, Any] = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "problem": "Problem 1: Klasyfikacja binarna wystąpienia opadu deszczu (is_rain)",
            "random_seed": seed,
            "sample_fraction": args.sample_fraction,
            "execution_time_seconds": elapsed_total,
            "data_split": {
                "strategy": "temporal",
                "train_condition": f"year <= {train_end_year}",
                "test_condition": f"year > {train_end_year}",
                "train_rows": n_train,
                "test_rows": n_test,
                "validation_method": f"TrainValidationSplit(trainRatio={val_train_ratio})",
                "selection_metric": selection_metric,
            },
            "leakage_prevention": {
                "excluded_columns": leakage_present,
                "pipeline_fit_scope": "Wyłącznie zbiór treningowy (Imputer, StringIndexer, OneHotEncoder, StandardScaler, model)",
                "class_weights_scope": "Wyłącznie zbiór treningowy",
            },
            "features": {
                "numeric_features": numeric_features,
                "cyclical_features": cyclical_features,
                "categorical_features": categorical_features,
                "assembled_feature_count": len(feature_names_lr),
            },
            "class_weights_train": weight_info,
            "models": {
                "logistic_regression": {
                    "model_path": str(lr_model_path),
                    "reload_verified": lr_reload_ok,
                    "tuning_time_seconds": lr_sec,
                    "num_configs_tested": len(lr_trials),
                    "best_params": lr_trials[0]["params"],
                    "best_val_score": lr_trials[0][f"val_{selection_metric}"],
                    "all_configs": lr_trials,
                    "test_metrics": lr_metrics,
                    "top_coefficients": lr_coefs[:15],
                },
                "gbt_classifier": {
                    "model_path": str(tree_model_path),
                    "reload_verified": gbt_reload_ok,
                    "tuning_time_seconds": gbt_sec,
                    "num_configs_tested": len(gbt_trials),
                    "best_params": gbt_trials[0]["params"],
                    "best_val_score": gbt_trials[0][f"val_{selection_metric}"],
                    "all_configs": gbt_trials,
                    "test_metrics": gbt_metrics,
                    "top_feature_importances": gbt_importances[:15],
                },
            },
            "winner_by_pr_auc": winner,
            "artifacts": {
                "comparison_csv": str(comparison_csv),
                "comparison_figure": str(fig_comp),
                "feature_importance_figure": str(fig_imp),
            },
        }
        with metrics_json_path.open("w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, ensure_ascii=False)

        logger.info("Etap 04 zakończony pomyślnie w %.2f s. Zwycięzca: %s", elapsed_total, winner)
    finally:
        if train_cached is not None:
            train_cached.unpersist(blocking=True)
        spark.stop()
        logger.info("Sesja SparkSession została poprawnie zamknięta.")


if __name__ == "__main__":
    main()
