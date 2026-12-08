# Scenariusz 7-minutowej prezentacji projektu (Obrona — Projekt 2, Apache Spark)

**Cel obrony:** zwięzłe zaprezentowanie działania aplikacji na żywo, udowodnienie braku wycieku danych (*Data Leakage*), pokazanie odczytu zapisanych modeli bez ponownego uczenia oraz merytoryczne uzasadnienie wyboru końcowych rozwiązań dla obu problemów analitycznych (wymóg na ocenę **5,0**).

---

## Przygotowanie przed startem (1 min przed wejściem)
1. Otwórz terminal w katalogu projektu (`conda activate bigdata_spark`).
2. Otwórz w edytorze:
   - `configs/config.yaml` (centralna konfiguracja i `random_seed: 42`),
   - `src/04_problem1_classification.py` (wykluczenie target leakage, podział czasowy i `Pipeline`),
   - wybrane wykresy: `01_correlation_heatmap_pearson.png`, `06_problem1_model_comparison.png`, `07_problem1_feature_importance.png`, `10_problem2_climate_world_map.png`, `12_problem1_roc_pr_curves.png`.
3. Miej gotową komendę do uruchomienia na żywo: `bash scripts/run_all.sh --demo`.

---

## Harmonogram wystąpienia (7 minut)

### 1. Wprowadzenie, dane i architektura Sparka (`0:00 – 1:00`, 1 min)
- **Zbiór danych:** NOAA GSOD (2007–2019), **5,5 GB**, **42 486 205** obserwacji dobowych z 15 201 stacji, wzbogacony metodą *broadcast left join* o metadane `isd-history.csv` (99,77% dopasowania).
- **Konwersja do Parquet (Etap 01):** format stałoszerokościowy (138 znaków, flagi `*` i `A–I`) sparsowany pozycyjnie z jawnym schematem → **9,1× kompresja** (5,5 GB → 606 MB) i odczyt `count()` w **0,20 s**.
- **Powtarzalność:** centralny `configs/config.yaml` (`random_seed: 42`), zamrożone środowisko Conda z wbudowanym OpenJDK 17 (`environment.yml`), świadome zarządzanie pamięcią (`persist(StorageLevel.MEMORY_AND_DISK)` + `unpersist()` w `finally`).

### 2. Czyszczenie danych i kluczowe wnioski z EDA (`1:00 – 2:15`, 1 min 15 s)
- **Czyszczenie (Etap 02):** zamiana sentineli `9999.9`/`999.9`/`99.99` na `NULL` (zweryfikowane `0` pozostałych), usunięcie `1` duplikatu po `(STN, WBAN, YEARMODA)`, oczyszczenie `1 319` rekordów *Null Island* `(0,0)`, rozbicie `FRSHTT` na 6 kolumn binarnych oraz uzasadnione usunięcie 3 kolumn >70% braków (`SNDP` 93,4%, `STATE` 77,5%, `GUST` 76,2%).
- **EDA w Sparku (Etap 03 — pokaż `01_correlation_heatmap_pearson.png`):**
  - 8 par silnej współliniowości ($|r| \ge 0{,}70$): blok temperatur (`TEMP–MAX` $0{,}98$) oraz fizyka barometryczna (`STP–ELEV_M` $-0{,}97$).
  - Wykrycie silnej korelacji Spearmana `PRCP–is_rain` ($\rho = 0{,}54$) potwierdzającej bezpośredni target leakage oraz ukrytego sentinela `ELEV_M = -999,9 m`.
  - Umiarkowane niezbalansowanie celu `is_rain`: **75,94% vs 24,06%** (stosunek `3,16 : 1`), identyczne w podziale czasowym.

### 3. Problem 1: Klasyfikacja `is_rain` bez Data Leakage (`2:15 – 4:00`, 1 min 45 s)
- **Pokaż w `src/04_problem1_classification.py` ochronę przed Data Leakage:**
  1. Jawne wykluczenie 7 kolumn wycieku celu (`PRCP`, `PRCP_FLAG`, `is_fog..is_tornado`).
  2. Podział czasowy **przed** jakimkolwiek uczeniem: `train <= 2015` (29,29 mln) vs `test 2016–2019` (13,20 mln).
  3. Wagi klas (`w0 = 0,658`, `w1 = 2,078`) policzone wyłącznie na `train`.
  4. Wszystkie transformatory (`Imputer(median)`, `StringIndexer`, `OneHotEncoder`, `VectorAssembler`, `StandardScaler`) zamknięte wewnątrz `pyspark.ml.Pipeline`.
- **Strojenie i porównanie (pokaż `06_problem1_model_comparison.png`, `12_problem1_roc_pr_curves.png` i `07_problem1_feature_importance.png`):**
  - `TrainValidationSplit` (10 konfiguracji, metryka selekcji `PR-AUC`).
  - **Zwycięzca: `GBTClassifier`** (`ROC-AUC = 0,8848`, `PR-AUC = 0,7088`, `F1 = 0,6594`, `Recall = 80,7%`) wyraźnie pokonuje `LogisticRegression` (`ROC-AUC = 0,7988`, `PR-AUC = 0,5216`, `F1 = 0,5576`), redukując fałszywe alarmy o **1,10 mln** przypadków.
  - **Uzasadnienie wyboru:** opady zależą od nieliniowych interakcji fizycznych (np. `dew_depression = TEMP - DEWP` z temperaturą i widzialnością `VISIB`). Wynik testowy pokrywa się z walidacyjnym (`0,7088` vs `0,7069`) → brak przeuczenia.

### 4. Problem 2: Grupowanie stref klimatycznych stacji (`4:00 – 5:30`, 1 min 30 s)
- **Osobne przygotowanie danych:** agregacja 42,49 mln wierszy w Sparku do **13 587** profili stacji ($\ge 365$ dni, $\ge 10$ miesięcy, `.cache()`), dedykowany `Pipeline` z `StandardScaler(withMean=False, withStd=True)` na 11 cechach klimatycznych (**bez `LAT`/`LON`**!).
- **Porównanie (`KMeans` vs `BisectingKMeans`, $k = 3 \dots 8$):** `KMeans (k = 5)` osiąga maksimum **Silhouette = 0,3129** (`WSSSE = 83 833`), bijąc `BisectingKMeans` dla każdego $k$.
- **Pokaż `10_problem2_climate_world_map.png` (efekt „wow” na obronie!):**
  - Bez znajomości współrzędnych geograficznych `KMeans (k = 5)` odtworzył pięć klasycznych stref klimatycznych Köppena: polarno-śnieżny K4 (Syberia, Kanada), umiarkowany deszczowy K1 (Europa, UK, Japonia), umiarkowany łagodny K2, suchy/pustynno-wyżynny K0 (Sahara, Arabia, Góry Skaliste, Outback, RPA — depresja punktu rosy $24,3^\circ\text{F}$, śr. wys. `1 163 m`) oraz tropikalny wilgotny K3 (Amazonia, Azja Płd.-Wsch., 15,9% dni z burzami).

### 5. Demo na żywo — odczyt zapisanych modeli bez treningu (`5:30 – 6:30`, 1 min)
- Uruchom w terminalu:
  ```bash
  bash scripts/run_all.sh --demo
  ```
  *(W trakcie krótkiej inferencji lub od razu po zakończeniu pokaż `reports/evaluation_verification.json`!)*
- Podkreśl kluczowy fakt: `retraining_performed: false`, wszystkie 4 `PipelineModel` wczytane z `models/` w ~90 s na 13,20 mln rekordach testowych i 13 587 stacjach z dokładnością $|\Delta| \le 10^{-6}$ oraz 100% zgodnością macierzy pomyłek i liczności klastrów.

### 6. Praktyczne znaczenie i ograniczenia (`6:30 – 7:00`, 30 s)
- **Zastosowania:** rolnictwo (harmonogram prac), lotnictwo (ryzyko ograniczonej widzialności/odladzanie), OZE (lokalizacja PV w strefie K0 vs wiatr w K2), ubezpieczenia klimatyczne.
- **Ograniczenia:** nierównomierne pokrycie stacjami (dominacja USA/Europy), rozdzielczość dobowa (kierunek rozwoju: predykcja wyprzedzająca `lag(1)` na kolejny dzień), niepełny rok 2019 oraz ograniczenia pojedynczej maszyny `local[*]`.

---

## Przewidywane pytania prowadzącej i gotowe odpowiedzi

1. **Dlaczego użyto `TrainValidationSplit` zamiast `CrossValidator`?**  
   Przy 29,29 mln wierszy zbiór walidacyjny 20% liczy aż **5,86 mln obserwacji**, co daje ekstremalnie niską wariancję estymacji metryk (wynik walidacyjny `0,7069` niemal pokrywa się z testowym `0,7088`), a jednocześnie pozwala w rozsądnym czasie lokalnym (~31 min) przetestować 10 konfiguracji obu algorytmów zamiast 3-krotnie dłuższego 3-fold CV.
2. **Dlaczego w Problemie 2 ustawiono `StandardScaler(withMean=False, withStd=True)`?**  
   Przesunięcie wszystkich punktów o stały wektor średnich nie zmienia żadnej odległości euklidesowej $\|\mathbf{x}-\mathbf{y}\|_2$ (a więc wyników `KMeans` i Silhouette), natomiast wycentrowanie całego zbioru w zerze powoduje w Spark MLlib zdegenerowany zerowy centroid startowy ($\|\mathbf{c}\| = 0$) blokujący pierwszy podział w `BisectingKMeans`.
3. **Jak rozwiązano problem pamięciowy przy trenowaniu na 42,5 mln rekordów?**  
   Po zdiagnozowaniu OOM przy `driver_memory=8g` i `parallelism=2` (dublowanie 4,36 GB wewnętrznych RDD w `LogisticRegression`) zastosowano `driver_memory=16g`, `parallelism=1` (15 rdzeni nadal pracuje równolegle na partycjach), `repartition(64)` + `persist(StorageLevel.MEMORY_AND_DISK)` wyłącznie na zbiorze treningowym oraz `cacheNodeIds=True` dla GBT.
4. **Skąd pewność, że nie ma wycieku danych ze zbioru testowego?**  
   Podział czasowy (`year <= 2015` vs `> 2015`) wykonywany jest przed wyznaczeniem wag klas i przed `.fit()` obiektu `Pipeline` (który wewnątrz dopasowuje `Imputer`, `StringIndexer`, `OneHotEncoder` i `StandardScaler` wyłącznie na treningu), a kolumny raportu opadów z tej samej doby (`PRCP`, `PRCP_FLAG`, pozostałe `FRSHTT`) zostały jawnie usunięte na samym początku.
