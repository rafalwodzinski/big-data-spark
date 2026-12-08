# Inteligentny system analizy danych meteorologicznych w Apache Spark (NOAA GSOD)

Projekt 2 z przedmiotu Big Data.  
Aplikacja zrealizowana w PySpark 3.5.5 (`Spark DataFrame` + `pyspark.ml`) na wielkoskalowym zbiorze NOAA GSOD (2007–2019, 5,5 GB, 42 486 205 rekordów) wzbogaconym o katalog stacji `isd-history.csv`.

---

## Zakres projektu i główne wyniki

System rozwiązuje dwa w pełni niezależne problemy analityczne z osobnym przygotowaniem danych, strojeniem hiperparametrów, trwałym zapisem modeli `PipelineModel` oraz niezależną weryfikacją odczytu bez ponownego uczenia:

### Problem 1 (Uczenie nadzorowane) — Klasyfikacja wystąpienia opadu deszczu (`is_rain`)
- **Podział czasowy (zero Data Leakage):** trening `year <= 2015` (`29 289 217` wierszy) | test `year > 2015` (`13 196 987` wierszy). Wykluczono `PRCP`, `PRCP_FLAG` oraz pozostałe flagi `FRSHTT`.
- **Pipeline:** `Imputer(median)` → `StringIndexer` → `OneHotEncoder` → `VectorAssembler` (33 cechy, w tym domenowe `dew_depression = TEMP - DEWP`, `temp_range = MAX - MIN` i cykliczne `sin`/`cos`) → `StandardScaler` (dla LR), wagi klas `class_weight` liczone wyłącznie na treningu.
- **Strojenie:** `TrainValidationSplit(trainRatio=0.8)` + `ParamGridBuilder` (10 konfiguracji, cel: `PR-AUC`).

| Model | Najlepsze hiperparametry | ROC-AUC | PR-AUC | F1-Score | Precision | Recall | Accuracy |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `LogisticRegression` (6 konfig.) | `regParam=0.001, elasticNetParam=0.5, maxIter=50` | `0.7988` | `0.5216` | `0.5576` | `0.4375` | `0.7687` | `0.7066` |
| `GBTClassifier` (4 konfig.) | `maxIter=30, maxDepth=6, stepSize=0.1` | `0.8848` | `0.7088` | `0.6594` | `0.5575` | `0.8068` | `0.7995` |

### Problem 2 (Uczenie nienadzorowane) — Grupowanie stref klimatycznych stacji
- **Agregacja w Sparku:** `42 486 204` obserwacji → `13 587` profili stacji (`≥ 365` dni i `≥ 10` aktywnych miesięcy), utrwalonych przez `.cache()`. Współrzędne `LAT`/`LON` wykluczono z cech (służą jako niezależna walidacja na mapie świata).
- **Pipeline:** `Imputer(median)` → `VectorAssembler` → `StandardScaler(withMean=False, withStd=True)` na 11 cechach klimatycznych.
- **Porównanie (`k = 3..8`, `seed=42`):** `KMeans (k = 5)` osiągnął najwyższy `Silhouette = 0.3129` (`WSSSE = 83 833.2`), przewyższając `BisectingKMeans` (najlepszy: `k = 3`, `Silhouette = 0.2826`) i odtwarzając 5 głównych stref klimatycznych Köppena.

---

## Struktura projektu

```text
big-data-spark/
├── configs/
│   └── config.yaml                     # Centralna konfiguracja (seed=42, ścieżki, zasoby Sparka, siatki ML)
├── data/
│   ├── raw/                            # Surowe dane NOAA GSOD (wykluczone z Git; zob. instrukcja pobrania)
│   └── processed/                      # Pliki Parquet (gsod_raw, gsod_clean, station_climate_profiles)
├── models/                             # Zapisane PipelineModel (problem1_lr, problem1_tree, problem2_*)
├── reports/
│   ├── cleaning_summary.json           # Audyt czyszczenia danych (Etap 02)
│   ├── eda_*.csv, eda_summary.json     # Tabele statystyczne i korelacje (Etap 03)
│   ├── problem1_*.{json,csv}           # Metryki klasyfikacji i strojenia (Etap 04)
│   ├── problem2_*.{json,csv}           # Metryki grupowania i profile klastrów (Etap 05)
│   ├── evaluation_verification.json    # Protokół weryfikacji zapisanych modeli bez treningu (Etap 06)
│   └── figures/                        # 12 wykresów wysokiej rozdzielczości (01_*.png .. 12_*.png)
├── scripts/
│   ├── 01_ingest_to_parquet.py         # Etap 01: stałoszerokościowy ingest GSOD + ISD -> Parquet
│   ├── 02_data_cleaning.py             # Etap 02: czyszczenie, kody braków, deduplikacja, FRSHTT
│   ├── 03_eda_statistics.py            # Etap 03: rozproszone EDA, korelacje Pearsona/Spearmana
│   ├── 04_problem1_classification.py   # Etap 04: Problem 1 (LR vs GBT + TrainValidationSplit)
│   ├── 05_problem2_clustering.py       # Etap 05: Problem 2 (KMeans vs BisectingKMeans, k=3..8)
│   ├── 06_evaluate_and_visualize.py    # Etap 06: inferencja z zapisanych modeli + wykresy 300 DPI
│   └── run_all.sh                      # Orkiestrator potoku (tryby: pełny, --demo, --sample)
├── src/
│   └── gsod/                           # Pakiet domenowy (reużywalne moduły Spark + ML)
│       ├── spark_session.py            # Fabryka SparkSession + ładowanie configs/config.yaml
│       ├── ingestion.py                # Schematy GSOD/ISD, parser stałoszerokościowy, broadcast join
│       ├── cleaning.py                 # Obsługa kodów braków, audyt, filtry fizyczne, FRSHTT
│       ├── eda.py                      # Statystyki opisowe, kwantyle, korelacje, histogramy, trendy
│       ├── features.py                 # Cechy domenowe/cykliczne, wagi klas, agregacja stacji, Pipeline
│       ├── modeling.py                 # Strojenie LR/GBT (P1), KMeans/BisectingKMeans i profile (P2)
│       ├── evaluation.py               # Metryki klasyfikacji, krzywe ROC/PR, weryfikacja modeli
│       └── visualization.py            # Generacja wszystkich 12 wykresów (Matplotlib/Seaborn)
├── environment.yml                     # Zamrożone środowisko Conda (Python 3.11 + OpenJDK 17 + PySpark 3.5.5)
└── README.md
```

---

## Wymagane wersje środowiska

Wszystkie zależności (wraz z wbudowanym OpenJDK 17, wymaganym przez Spark 3.5.x — bez konieczności globalnej instalacji Javy) zamrożono w [`environment.yml`](environment.yml):

| Pakiet | Wersja | Pakiet | Wersja |
| :--- | :--- | :--- | :--- |
| `python` | `3.11.18` | `pandas` | `2.2.3` |
| `openjdk` | `17.0.9` | `pyarrow` | `18.1.0` |
| `pyspark` | `3.5.5` | `matplotlib` | `3.11.2` |
| `pyyaml` | `6.0.3` | `seaborn` | `0.13.2` |
| `numpy` | `1.26.4` | | |

---

## Instrukcja pobrania surowych danych

Surowe dane pochodzą z publicznego archiwum NOAA National Centers for Environmental Information (NCEI) — Global Surface Summary of the Day (GSOD):
- Archiwum dzienne GSOD: <https://www.ncei.noaa.gov/data/global-summary-of-the-day/archive/>
- Katalog stacji ISD (`isd-history.csv`): <https://www.ncei.noaa.gov/pub/data/noaa/isd-history.csv>
- Opis formatu (`GSOD_DESC.txt`): dołączony w `data/raw/GSOD_DESC.txt`

Aby odtworzyć pełny potok od Etapu 01, należy umieścić w katalogu `data/raw/`:
1. `data/raw/gsod_full.csv` — scalony plik obserwacji GSOD z lat 2007–2019 (5,5 GB, format stałoszerokościowy 138 znaków/wiersz — wygenerowany np. skryptem `prepare_hdfs_data.py` z Projektu 1 lub poprzez konkatenację rozpakowanych rocznych plików `.op.gz` z archiwum NOAA).
2. `data/raw/isd-history.csv` — katalog metadanych stacji NOAA ISD (2,8 MB).

*(Do szybkiego testu parsera w katalogu `data/raw/` dołączono lekką próbkę `sample.csv`.)*

---

## Instrukcja uruchomienia

### 1. Utworzenie i aktywacja środowiska Conda
```bash
mamba env create -f environment.yml   # lub: conda env create -f environment.yml
conda activate bigdata_spark
```

### 2. Uruchomienie przez skrypt orkiestrujący (`scripts/run_all.sh`)
```bash
# Tryb DEMO (na prezentację): wczytanie 4 zapisanych modeli i weryfikacja 100% zgodności metryk (~90 s)
bash scripts/run_all.sh --demo

# Pełny potok od zera na wszystkich 42,49 mln rekordów (Etapy 01 -> 06)
bash scripts/run_all.sh

# Szybki test integracyjny potoku na próbce (Etap 01 --sample + Problem 1 1% + Problem 2)
bash scripts/run_all.sh --sample
```

### 3. Uruchomienie pojedynczych etapów ręcznie
```bash
python -m scripts.01_ingest_to_parquet              # Etap 01: CSV (5,5 GB) -> Parquet (606 MB)
python -m scripts.02_data_cleaning                  # Etap 02: czyszczenie -> gsod_clean.parquet (776 MB)
python -m scripts.03_eda_statistics                 # Etap 03: rozproszone EDA i wykresy 01-05
python -m scripts.04_problem1_classification        # Etap 04: Problem 1 (LR vs GBT, 10 konfiguracji)
python -m scripts.05_problem2_clustering            # Etap 05: Problem 2 (KMeans vs BisectingKMeans, k=3..8)
python -m scripts.06_evaluate_and_visualize         # Etap 06: weryfikacja zapisanych modeli + wykresy 300 DPI
```

> **Uwaga sprzętowa:** Domyślna konfiguracja w `configs/config.yaml` przydziela `spark.driver.memory: "16g"` i `ml.parallelism: 1`. Na maszynach z 16 GB RAM można zmniejszyć `driver_memory` do `"8g"`.
