"""Centralna fabryka sesji SparkSession oraz moduł ładowania konfiguracji.

Wczytuje limity zasobów i ustawienia uruchomieniowe Sparka z pliku
``configs/config.yaml``, zapewniając spójną i powtarzalną konfigurację
na każdym etapie potoku przetwarzania.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Any

import yaml
from pyspark.sql import SparkSession

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Wczytuje plik konfiguracyjny YAML z dysku.

    Args:
        config_path: Opcjonalna ścieżka do pliku YAML. Domyślnie używa
            ``<katalog_projektu>/configs/config.yaml``.

    Returns:
        Słownik z wczytaną konfiguracją projektu.
    """
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    if not path.exists():
        raise FileNotFoundError(f"Nie znaleziono pliku konfiguracyjnego: {path}")
    with path.open("r", encoding="utf-8") as fh:
        config = yaml.safe_load(fh)
    if not isinstance(config, dict):
        raise ValueError(
            f"Nieprawidłowa konfiguracja YAML w {path}: oczekiwano słownika (mapping)."
        )
    return config


def resolve_path(path_value: str | Path) -> Path:
    """Rozwiązuje ścieżkę z konfiguracji względem katalogu głównego projektu."""
    p = Path(path_value)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def create_spark_session(
    config: dict[str, Any] | None = None,
    config_path: str | Path | None = None,
    app_name: str | None = None,
) -> SparkSession:
    """Inicjalizuje i konfiguruje sesję Apache Spark (SparkSession).

    Ustawia parametry ``spark.driver.memory``, ``spark.sql.shuffle.partitions``,
    kompresję Parquet oraz dodatkowe opcje z sekcji ``spark.extra_conf`` pliku
    ``config.yaml``. Dodatkowo przypina zmienne ``PYSPARK_PYTHON`` oraz
    ``PYSPARK_DRIVER_PYTHON`` do bieżącego interpretera (środowiska conda).

    Args:
        config: Opcjonalny słownik konfiguracji. Jeśli None, wczytywany z ``config_path``.
        config_path: Opcjonalna ścieżka do pliku ``config.yaml``.
        app_name: Opcjonalne nadpisanie nazwy aplikacji (``spark.app.name``).

    Returns:
        Skonfigurowana instancja ``SparkSession``.
    """
    cfg = config if config is not None else load_config(config_path)
    spark_cfg = cfg.get("spark", {})

    # Wymuszenie użycia tego samego interpretera Pythona (środowiska conda) przez workery Sparka
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

    resolved_app_name = app_name or spark_cfg.get("app_name", "GSOD_BigData_Spark")
    master = spark_cfg.get("master", "local[*]")
    driver_memory = str(spark_cfg.get("driver_memory", "8g"))
    driver_max_result_size = str(spark_cfg.get("driver_max_result_size", "2g"))
    shuffle_partitions = str(spark_cfg.get("shuffle_partitions", 64))
    parquet_compression = str(spark_cfg.get("parquet_compression", "snappy"))

    builder = (
        SparkSession.builder.appName(resolved_app_name)
        .master(master)
        .config("spark.driver.memory", driver_memory)
        .config("spark.driver.maxResultSize", driver_max_result_size)
        .config("spark.sql.shuffle.partitions", shuffle_partitions)
        .config("spark.sql.parquet.compression.codec", parquet_compression)
    )

    for key, value in spark_cfg.get("extra_conf", {}).items():
        builder = builder.config(str(key), str(value))

    spark = builder.getOrCreate()

    log_level = str(spark_cfg.get("log_level", "WARN")).upper()
    spark.sparkContext.setLogLevel(log_level)

    logger.info(
        "Zainicjalizowano SparkSession: app=%s, master=%s, version=%s, "
        "driver_memory=%s, shuffle_partitions=%s",
        resolved_app_name,
        master,
        spark.version,
        driver_memory,
        shuffle_partitions,
    )
    return spark
