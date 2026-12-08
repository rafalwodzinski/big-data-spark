#!/usr/bin/env bash
# =============================================================================
# Skrypt orkiestrujący cały potok przetwarzania i uczenia maszynowego (PySpark)
# Projekt 2: Inteligentny system analizy danych NOAA GSOD w Apache Spark
#
# Tryby uruchomienia:
#   bash scripts/run_all.sh           -> pełny potok (Etapy 01 -> 06, 42,5 mln wierszy)
#   bash scripts/run_all.sh --demo    -> tryb prezentacji: wyłącznie inferencja
#                                        i weryfikacja zapisanych modeli (Etap 06, ~90 s)
#   bash scripts/run_all.sh --sample  -> szybki test end-to-end na próbce (Etap 01 --sample
#                                        + Problem 1 na 1% próbce + Problem 2 + weryfikacja)
#   bash scripts/run_all.sh --help    -> wyświetlenie pomocy
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

ENV_NAME="bigdata_spark"
MODE="full"

usage() {
    cat <<EOF
Użycie: bash scripts/run_all.sh [OPCJA]

Opcje:
  (brak)        Pełny potok: Etapy 01 -> 02 -> 03 -> 04 -> 05 -> 06 (42,49 mln rekordów)
  --demo        Tryb demo na prezentację: wczytanie zapisanych modeli i weryfikacja metryk (Etap 06)
  --eval-only   Alias dla --demo
  --sample      Szybki test integracyjny potoku (Etap 04 z --sample-fraction 0.01)
  -h, --help    Wyświetlenie tej pomocy
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --demo|--eval-only)
            MODE="demo"
            shift
            ;;
        --sample)
            MODE="sample"
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "[BŁĄD] Nieznana opcja: $1" >&2
            usage
            exit 1
            ;;
    esac
done

# Wybór sposobu uruchomienia Pythona w środowisku Conda (bigdata_spark)
run_py() {
    if [[ "${CONDA_DEFAULT_ENV:-}" == "${ENV_NAME}" ]]; then
        python "$@"
    elif command -v mamba >/dev/null 2>&1; then
        mamba run -n "${ENV_NAME}" python "$@"
    elif command -v conda >/dev/null 2>&1; then
        conda run -n "${ENV_NAME}" python "$@"
    else
        echo "[BŁĄD] Nie aktywowano środowiska '${ENV_NAME}' i nie znaleziono mamba/conda w PATH." >&2
        exit 1
    fi
}

run_stage() {
    local title="$1"
    shift
    echo ""
    echo "============================================================================="
    echo "  ${title}"
    echo "============================================================================="
    local t0
    t0=$(date +%s)
    run_py "$@"
    local t1
    t1=$(date +%s)
    echo "[OK] Zakończono etap w $((t1 - t0)) s."
}

TOTAL_START=$(date +%s)

echo "============================================================================="
echo "  GSOD Big Data Spark ML — Orkiestrator potoku (tryb: ${MODE})"
echo "  Katalog projektu: ${PROJECT_ROOT}"
echo "  Środowisko Conda: ${ENV_NAME}"
echo "============================================================================="

if [[ "${MODE}" == "demo" ]]; then
    run_stage \
        "TRYB DEMO (Etap 06): Wczytanie zapisanych modeli PipelineModel i weryfikacja metryk" \
        -m src.06_evaluate_and_visualize
elif [[ "${MODE}" == "sample" ]]; then
    run_stage "Etap 01 (test): Konwersja sample.csv do tymczasowego Parquet" \
        -m src.01_ingest_to_parquet --sample --output data/processed/_smoke_sample.parquet
    rm -rf data/processed/_smoke_sample.parquet
    run_stage "Etap 04 (próbka 1%): Klasyfikacja is_rain (LR vs GBT)" \
        -m src.04_problem1_classification --sample-fraction 0.01
    run_stage "Etap 05: Grupowanie stref klimatycznych stacji (KMeans vs BisectingKMeans)" \
        -m src.05_problem2_clustering
else
    run_stage "Etap 01: Ingest surowego GSOD (5,5 GB) i metadanych ISD do Parquet" \
        -m src.01_ingest_to_parquet
    run_stage "Etap 02: Czyszczenie danych, deduplikacja, flagi, FRSHTT i raport jakości" \
        -m src.02_data_cleaning
    run_stage "Etap 03: Rozproszona analiza eksploracyjna (EDA) i korelacje" \
        -m src.03_eda_statistics
    run_stage "Etap 04 (Problem 1): Klasyfikacja opadów is_rain (LogisticRegression vs GBTClassifier)" \
        -m src.04_problem1_classification
    run_stage "Etap 05 (Problem 2): Grupowanie stref klimatycznych (KMeans vs BisectingKMeans)" \
        -m src.05_problem2_clustering
    run_stage "Etap 06: Weryfikacja zapisanych modeli bez treningu i komplet wykresów (300 DPI)" \
        -m src.06_evaluate_and_visualize
fi

TOTAL_END=$(date +%s)
echo ""
echo "============================================================================="
echo "  ZAKOŃCZONO POMYŚLNIE (tryb: ${MODE}) w łącznym czasie $((TOTAL_END - TOTAL_START)) s."
echo "============================================================================="
