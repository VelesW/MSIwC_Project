# MSIwC_Project

**FlowWatch** – wykrywanie anomalii w ruchu sieciowym TCP/IP (CIC-IDS2017: ruch normalny, DoS Hulk, FTP-Patator) metodą nadzorowaną (Random Forest) i nienadzorowaną (autoencoder uczony wyłącznie na ruchu normalnym), wraz z eksperymentem zero-day, testami automatycznymi i sprawozdaniem końcowym w języku polskim (`docs_pl/report/latex/report_pl.pdf`).

Wymagania: Python 3.12, zależności przypięte w `requirements.txt` (`requirements-dev.txt` dodaje pytest), CPU wystarcza. Dane: zbiór [Network Intrusion Dataset – CIC-IDS2017](https://www.kaggle.com/datasets/chethuhn/network-intrusion-dataset) z serwisu Kaggle; pliki `*-no-metadata.parquet` należy umieścić w katalogu `dataset/`.

Uruchomienie (z katalogu głównego projektu):

```
pip install -r requirements-dev.txt   # wersje przypięte (requirements.txt + pytest)
python -m src.data.data_prep        # czyszczenie  -> dataset/processed/cicids2017_clean.parquet
python -m src.data.preprocessing    # pre-processing, podziały -> dataset/processed/e*/
python -m src.models.random_forest    # Random Forest (E1, E3) -> dataset/processed/results/
python -m src.models.autoencoder      # autoencoder (E2, E3) -> dataset/processed/results/ae_*
python -m src.reporting.evaluate         # ewaluacja bez treningu -> results/tables/*.csv, results/manifest.json
python -m src.reporting.visualize        # wykresy i podsumowanie -> results/figures/*.png, results/summary.md
python -m src.reporting.report_tables    # tabele i liczby sprawozdania -> docs_pl/report/latex/generated/
python -m pytest               # testy potoku danych, artefaktów i sprawozdania
```

Układ katalogów: `dataset/` (dane, modele, predykcje per przepływ – duże, poza gitem) oraz `results/` (tabele CSV, wykresy, podsumowanie, manifest – małe, w repozytorium).

```
src/
  data/       data_prep.py, preprocessing.py      czyszczenie i pre-processing
  models/     random_forest.py, autoencoder.py    modele (E1, E2, E3)
  reporting/  evaluate.py, visualize.py, report_tables.py
tests/        testy pytest
dataset/      dane i artefakty (poza gitem)
results/      tabele, wykresy, manifest
docs_pl/      plan projektu (PDF) i sprawozdanie (report/latex/)
```

## 1. Czyszczenie danych (`src/data/data_prep.py`)

Wczytuje osiem plików Parquet, dodaje kolumnę `Day`, łączy je w jeden zbiór i ujednolica etykiety (naprawa kodowania `Web Attack`, grupowanie w rodziny w kolumnie `Category`, flaga `is_attack`). Następnie:

- usuwa wiersze z NaN/Inf,
- usuwa kolumny stałe, puste i zduplikowane matematycznie (np. `Subflow *`, `Packet Length Variance`),
- usuwa wiersze z niemożliwymi wartościami ujemnymi (błąd CICFlowMeter),
- zamienia wartość `-1` w `Init Fwd/Bwd Win Bytes` na `0` i dodaje flagi `... Missing`,
- usuwa wiersze o identycznych cechach, a różnych etykietach (sprzeczne),
- usuwa duplikaty po cechach w całym zbiorze (ten sam przepływ nie trafi jednocześnie do train i test).

Wynik: 2 228 430 wierszy, 65 kolumn.

## 2. Pre-processing (`src/data/preprocessing.py`)

Zakres zgodny z planem projektu: `Benign`, `DoS Hulk`, `FTP-Patator` (Brute Force FTP) – 2 070 882 przepływy.

Najpierw następuje podział, a każdy krok uczący się z danych (filtr korelacji, ranking cech, skaler) jest dopasowywany **wyłącznie do zbioru treningowego** (brak wycieku danych). Klasa `Preprocessor`:

1. `log1p` na cechach o rozkładzie z ciężkim ogonem (wszystkie poza flagami 0/1 i `Protocol`),
2. kodowanie one-hot `Protocol` (0, 6, 17),
3. usunięcie cech silnie skorelowanych (|r| > 0,95),
4. (tylko Random Forest) wybór 30 najważniejszych cech wg ważności z Random Forest; autoencoder nie używa selekcji nadzorowanej, bo nie może „widzieć" etykiet ataków,
5. skalowanie Min-Max.

### Podziały danych (seed 42, warstwowo wg etykiety)

| Eksperyment | Katalog wyjściowy | Trening | Walidacja / test |
|---|---|---|---|
| E1 Random Forest | `e1_rf/` | 70% (30 cech) | 15% / 15% |
| E2 Autoencoder | `e2_ae/` | tylko `Benign` z treningu E1 (39 cech) | walidacja i test jak w E1 (próg z walidacji) |
| E3 zero-day (`DoS Hulk`) | `e3_dos_hulk_rf/`, `e3_dos_hulk_ae/` | jak E1 bez DoS Hulk | test + wszystkie przepływy DoS Hulk |
| E3 zero-day (`FTP-Patator`) | `e3_ftp-patator_rf/`, `e3_ftp-patator_ae/` | jak E1 bez FTP-Patator | test + wszystkie przepływy FTP-Patator |

Rozmiary (Benign / DoS Hulk / FTP-Patator): train 1 324 680 / 120 788 / 4 149, val 283 860 / 25 883 / 889, test 283 861 / 25 883 / 889.

Każdy katalog zawiera `train.npz`, `val.npz`, `test.npz` (`X` – macierz float32, `y_bin` – 0/1, `y_multi` – 0=Benign, 1=DoS Hulk, 2=FTP-Patator), `scaler.joblib` oraz `features.json` (lista cech, odrzucone cechy skorelowane, ważności). Katalog `e3_*_ae` używa preprocesora z E2 i zawiera tylko `test.npz`.

Uwaga: wartości walidacyjne/testowe mogą nieznacznie wychodzić poza [0, 1] (skaler uczony tylko na treningu) – to zamierzone.

## 3. Metoda prosta: Random Forest (`src/models/random_forest.py`)

Uczenie nadzorowane na tablicach z `src/data/preprocessing.py`. Dla każdego eksperymentu trenowane są dwa modele (`RandomForestClassifier`, 100 drzew, `n_jobs=-1`, seed 42): **binarny** (Benign / Attack) i **wieloklasowy** (Benign / DoS Hulk / FTP-Patator). Jedyny hiperparametr dobierany na zbiorze walidacyjnym (wg macro-F1) to `class_weight` ∈ {brak, `balanced_subsample`} – ze względu na niezbalansowaną klasę FTP-Patator (~0,3% danych). Wyniki raportowane są wyłącznie na zbiorze testowym.

Wyniki (`dataset/processed/results/<eksperyment>_metrics.json` – dokładność, F1, precision/recall na klasę, macierz pomyłek, czasy, ważność cech; modele w `*_models.joblib`).

### E1 – klasyfikacja (zbiór testowy: 310 633 przepływy)

| Model | Accuracy | F1 macro | Czas treningu | Predykcja (cały test) |
|---|---|---|---|---|
| binarny | 0,9999 | 0,9996 | 51 s | 0,2 s |
| wieloklasowy | 0,9999 | 0,9993 | 43 s | 0,2 s |

Macierz pomyłek (wieloklasowa; wiersze – klasa prawdziwa, kolumny – przewidziana: Benign, DoS Hulk, FTP-Patator):

|  | Benign | DoS Hulk | FTP-Patator |
|---|---|---|---|
| Benign | 283 841 | 19 | 1 |
| DoS Hulk | 23 | 25 860 | 0 |
| FTP-Patator | 1 | 0 | 888 |

Najważniejsze cechy: `Bwd Packet Length Std`, `Packet Length Max`, `Fwd IAT Std`, `Idle Mean`, `Flow IAT Std`.

### E3 – zero-day dla Random Forest

Model trenowany bez jednego ataku, test zawiera wszystkie jego przepływy:

| Atak pominięty w treningu | Wykryty jako atak (binarny / wieloklasowy) | Accuracy (test) | F1 macro (binarny) |
|---|---|---|---|
| DoS Hulk (172 554 przepływów) | 0,00 / 0,00 | 0,6227 | 0,3885 |
| FTP-Patator (5 927 przepływów) | 0,00 / 0,00 | 0,9811 | 0,9430 |

Random Forest całkowicie nie wykrywa nieznanego ataku (wszystkie przepływy uznaje za ruch normalny) – to punkt odniesienia dla autoencodera (E2/E3). Uwaga: F1 macro dla FTP-Patator jest wysokie tylko dlatego, że atak stanowi ~2% zbioru testowego; miarą istotną jest recall na nieznanym ataku.

### Uwagi
- Wyniki E1 bliskie 100% są typowe dla CIC-IDS2017 (ataki są łatwo separowalne po statystykach przepływów, a zbiór ma znane artefakty); wnioski o skuteczności warto opierać na E3 i na klasach mniejszościowych.
- Podział jest losowy po przepływach (po deduplikacji), więc przepływy z tej samej sesji ataku mogą trafić jednocześnie do train i test, co dodatkowo zawyża wynik E1.
- Pełny przebieg `random_forest.py` trwa ok. 9 minut (16 rdzeni); `--e1-only` wykonuje tylko E1.

## 4. Metoda zaawansowana: autoencoder (`src/models/autoencoder.py`)

Uczenie bez nadzoru (TensorFlow/Keras, CPU). Sieć gęsta 39 → 128 → 64 → 32 → 64 → 128 → 39 (ReLU, wyjście sigmoid, strata MSE, Adam, batch 512, EarlyStopping + ReduceLROnPlateau, seed 42) trenowana **wyłącznie na ruchu `Benign`** z `e2_ae/train.npz` (1 324 680 przepływów). Walidacja w trakcie treningu używa tylko ruchu normalnego ze zbioru walidacyjnego. Żaden atak nie jest używany w treningu, więc w testach każdy atak jest dla modelu „zero-day". Trening: 40 epok, ok. 4,5 min; predykcja całego zbioru testowego ok. 0,6 s.

**Miara anomalii.** Z reszty rekonstrukcji `r = x − x̂` liczone są dwie miary: zwykły błąd średniokwadratowy (`mse`) oraz odległość Mahalanobisa `rᵀC⁻¹r`, gdzie `C` to kowariancja reszt na ruchu normalnym ze zbioru treningowego (`mahalanobis`, miara podstawowa; macierz zapisana w `ae_residual_precision.npy`). Przepływ jest uznawany za atak, gdy miara przekracza próg wyznaczany na zbiorze walidacyjnym:
- **podstawowy (bez nadzoru):** 99. percentyl miary dla ruchu normalnego (FPR ≈ 1%),
- **referencyjny („oracle"):** próg maksymalizujący F1 na walidacji (wymaga etykiet ataków, więc jest tylko górną granicą).

Wyniki: `dataset/processed/results/ae_metrics.json` (obie miary, `scores.mse` / `scores.mahalanobis`), `ae_model.keras`, `ae_test_errors.npz`.

### Strojenie (poprawa względem pierwszej wersji)

Pierwsza wersja (32-16-8, MSE) dawała recall DoS Hulk 0,59 i F1 0,68 przy progu p99. Sprawdzono 8 architektur (25 epok, `AUC` na zbiorze **walidacyjnym**, ruch normalny kontra dany atak; AUC jest niezależne od progu):

| Architektura (enkoder) | AUC DoS Hulk (MSE / Mahal.) | AUC FTP-Patator (MSE / Mahal.) |
|---|---|---|
| 32-16-8 (wersja początkowa) | 0,972 / 0,976 | 0,802 / 0,899 |
| 64-32-16 | 0,976 / 0,975 | 0,843 / 0,900 |
| 64-32-16-8 | 0,967 / 0,980 | 0,910 / 0,928 |
| **128-64-32 (wybrana)** | **0,980 / 0,983** | 0,938 / **0,941** |
| 32-16-4 | 0,964 / 0,971 | 0,950 / 0,932 |
| 48-24-12 | 0,974 / 0,980 | 0,826 / 0,892 |
| 64-32 | 0,978 / 0,981 | 0,861 / 0,894 |
| 128-64-32-16 | 0,977 / 0,983 | 0,884 / 0,919 |

Szersza sieć rekonstruuje ruch normalny dokładniej (strata walidacyjna 7·10⁻⁵ vs 1,1·10⁻³), przez co ataki wyraźniej odstają. Miara Mahalanobisa daje niewielką poprawę AUC; na progu p99 obie miary są porównywalne.

**Zastrzeżenie metodologiczne:** wybór architektury i miary opierał się na AUC liczonym na walidacji z etykietami ataków (dla DoS Hulk i FTP-Patator łącznie), czyli w pewnym stopniu „zna" oba ataki – wynik E3 jest przez to nieznacznie optymistyczny w stosunku do w pełni „ślepego" zero-day. Zbiór testowy nie był używany do strojenia.

### E2 – detekcja obu ataków jako anomalii (test: 310 633 przepływy)

| Wersja | Próg | Accuracy | Precision | Recall | F1 | FPR | Recall DoS Hulk | Recall FTP-Patator | AUC |
|---|---|---|---|---|---|---|---|---|---|
| początkowa (32-16-8, MSE) | p99 | 0,954 | 0,849 | 0,571 | 0,682 | 0,010 | 0,590 | 0,001 | 0,966 |
| **128-64-32, Mahalanobis** | p99 | 0,973 | 0,884 | 0,792 | 0,836 | 0,010 | 0,819 | 0,002 | 0,982 |
| 128-64-32, Mahalanobis | oracle | 0,976 | 0,933 | 0,783 | 0,851 | 0,005 | 0,809 | 0,000 | 0,982 |
| 128-64-32, MSE | p99 | 0,975 | 0,886 | 0,809 | 0,845 | 0,010 | 0,836 | 0,006 | 0,979 |

Wpływ progu (128-64-32, Mahalanobis; percentyl miary dla ruchu normalnego na walidacji):

| Percentyl | Precision | Recall | F1 | FPR | Recall DoS Hulk | Recall FTP-Patator |
|---|---|---|---|---|---|---|
| 90 | 0,475 | 0,965 | 0,637 | 0,100 | 0,964 | 0,987 |
| 95 | 0,631 | 0,904 | 0,743 | 0,050 | 0,925 | 0,289 |
| 97 | 0,738 | 0,878 | 0,802 | 0,029 | 0,908 | 0,007 |
| 98 | 0,801 | 0,846 | 0,823 | 0,020 | 0,875 | 0,007 |
| 99 | 0,884 | 0,792 | 0,836 | 0,010 | 0,819 | 0,002 |
| 99,5 | 0,939 | 0,775 | 0,849 | 0,005 | 0,802 | 0,000 |
| 99,9 | 0,969 | 0,298 | 0,456 | 0,001 | 0,308 | 0,000 |

### E3 – zero-day (ten sam model, test z całym pominiętym atakiem)

Autoencoder nie widział ataków w treningu, więc ten sam model jest oceniany na zbiorach testowych z `e3_*_ae/test.npz`. Dla porównania Random Forest trenowany bez danego ataku (sekcja 3):

| Atak nieznany modelowi | Autoencoder p99 (recall / F1 ataku) | Autoencoder oracle (recall / F1) | Random Forest (recall) |
|---|---|---|---|
| DoS Hulk | 0,821 / 0,891 | 0,810 / 0,889 | 0,000 |
| FTP-Patator | 0,002 / 0,760 | 0,000 / 0,772 | 0,000 |

(Recall wersji początkowej dla DoS Hulk: 0,590.) **Zakres miar:** recall dotyczy wyłącznie nieznanego ataku, a F1 liczone jest dla *wszystkich* ataków w zbiorze testowym E3 (łącznie z atakiem znanym). Stąd dla FTP-Patator F1 0,76 przy recall 0,002 – F1 pochodzi niemal w całości z DoS Hulk. Pełne zestawienie z jawną kolumną `scope`: sekcja 5.

### Wnioski
- Hipoteza robocza potwierdza się dla **DoS Hulk**: Random Forest nie wykrywa go wcale, autoencoder ok. 82% przy FPR ≈ 1%.
- **FTP-Patator:** przy progu p99 nadal niewykryty (recall ≈ 0,2%), ale po strojeniu AUC wzrosło z 0,80 do ok. 0,94, a przy p90 (FPR 10%) wykrywanych jest 98,7% tych ataków. Przepływy FTP-Patator tworzą bardzo wąskie skupisko (miara ≈ 10²) nad większością ruchu normalnego, ale pod jego górnym ogonem – przy rozsądnym FPR nie da się ich odciąć jednym progiem. To ograniczenie detekcji opartej na statystykach pojedynczego przepływu.
- Dobór progu jest kluczowy: recall DoS Hulk spada skokowo między p99,5 a p99,9, bo część przepływów tworzy skupisko tuż przy progu.
- Wyniki pochodzą z jednego uruchomienia (seed 42); przedziały ufności (bootstrap po zbiorze testowym) – sekcja 5.

## 5. Testy eksperymentalne i wizualizacja (`src/reporting/evaluate.py`, `src/reporting/visualize.py`)

Etap 5 **nie trenuje** modeli. Przepływ danych jest jednokierunkowy, z jednym źródłem prawdy:

```
dataset/processed/e*/test.npz + dataset/processed/results/ (modele, metryki JSON)
   └─ src/reporting/evaluate.py  -> dataset/processed/predictions/<test_set>.parquet   (wyniki per przepływ, poza gitem)
                       -> results/tables/*.csv, results/manifest.json         (w repozytorium)
        └─ src/reporting/visualize.py -> results/figures/*.png, results/summary.md      (czyta tylko CSV + parquet)
```

`evaluate.py` wczytuje zapisane modele (Random Forest `*_models.joblib`, autoencoder `ae_model.keras` + `ae_residual_precision.npy`), ocenia nimi każdy zbiór testowy i **sprawdza, czy wynik zgadza się z metrykami zapisanymi podczas treningu** (macierze pomyłek RF i AE muszą być identyczne, a wyniki AE zgodne z `ae_test_errors.npz`). Przy niezgodności przerywa działanie z komunikatem, który krok potoku trzeba uruchomić ponownie, dzięki czemu tabele i wykresy nie powstaną z nieaktualnych artefaktów. Sprawdza też, że RF i AE w E3 są oceniane na **tych samych wierszach** (identyczne etykiety w `e3_*_rf/test` i `e3_*_ae/test`). Ponieważ E1 i E2 również dzielą zbiór testowy, wszystkie porównania RF vs AE są parowane.

**Przedziały ufności.** 95% bootstrap percentylowy (1000 powtórzeń, seed 42) po wierszach zbioru testowego. Wszystkie miary zliczeniowe zależą tylko od tablicy (klasa prawdziwa × predykcja), więc losowanie wierszy ze zwracaniem jest równoważne losowaniu wielomianowemu po komórkach tablicy. Wynik jest dokładny i trwa milisekundy. Przedziały opisują tylko zmienność próby testowej, nie losowość treningu (jeden trening, seed 42). Gdy zdarzeń jest 0 (np. recall 0/n), przedział zapada się do [0, 0]; górna granica wynosi wtedy ok. 3/n (reguła trzech).

**Zakres miar (`scope`).** Każdy wiersz `metrics.csv` ma jawny zakres:
- `all_flows` – accuracy i AUC, liczone na wszystkich przepływach;
- `attack` – precision / recall / F1, gdy wszystkie ataki łącznie tworzą klasę pozytywną;
- `benign` – FPR;
- nazwa ataku – odsetek przepływów tego ataku oznaczonych jako dowolny atak;
- dla modelu wieloklasowego `class_*` – miary dokładnie tej klasy.

### Tabele (`results/tables/`, CSV: UTF-8, separator `,`, kropka dziesiętna, pełna precyzja, jednostki w nazwach kolumn)

| Plik | Zawartość |
|---|---|
| `metrics.csv` | format długi: eksperyment, zbiór testowy, model, wariant, `scope`, miara, wartość, CI 95%, liczność |
| `confusion_matrices.csv` | macierze pomyłek (wiersze: 3 klasy prawdziwe; kolumny: Benign/Attack lub 3 klasy) dla E1, E2 i E3 |
| `e2_threshold_sweep.csv` | wpływ progu (percentyl wyniku ruchu normalnego na walidacji) na precision/recall/F1/FPR i recall na atak; obie miary anomalii |
| `ae_thresholds.csv` | wszystkie progi autoencodera (wyznaczone na walidacji) z opisem reguły |
| `e3_zero_day.csv` | E3: RF vs AE na tych samych wierszach – recall nieznanego ataku, FPR, accuracy, precision, F1 (z CI), AUC nieznany atak vs ruch normalny |
| `timing.csv` | czasy treningu i predykcji (s, µs na przepływ) |
| `rf_feature_importance.csv` | ranking ważności cech Random Forest (E1 i oba E3) |
| `ae_training_history.csv` | strata treningowa/walidacyjna i learning rate per epoka |
| `summary.csv` | tabela zbiorcza (jak niżej) |

`results/manifest.json` – proweniencja: commit git (i flaga niezatwierdzonych zmian), wersje Pythona i pakietów, seed, sumy SHA-256 artefaktów wejściowych, tabel i wykresów. Celowo bez znacznika czasu: ponowne uruchomienie na tych samych danych daje identyczne pliki.

### Wykresy (`results/figures/`)

Paleta Okabe-Ito (odporna na daltonizm), stały kolor dla każdego bytu: Random Forest – niebieski, autoencoder – pomarańczowy; Benign – szary, DoS Hulk – cynobrowy, FTP-Patator – zielony.

| Plik | Zawartość |
|---|---|
| `e1_rf_confusion.png` | macierze pomyłek Random Forest (binarna i wieloklasowa; wiersze: 3 klasy prawdziwe) |
| `e1_rf_feature_importance.png` | 15 najważniejszych cech |
| `e2_ae_error_distribution.png` | rozkład miary anomalii wg klasy z progami p99 i oracle |
| `e2_ae_roc.png` | krzywa ROC autoencodera (oś FPR logarytmiczna – IDS pracuje przy FPR ≪ 1%) z punktami pracy |
| `e2_ae_pr_curve.png` | krzywa precision-recall (bardziej miarodajna niż ROC przy ~9% ataków) |
| `e2_ae_threshold_sweep.png` | wpływ progu: miary łączne oraz recall osobno dla każdego ataku |
| `e2_ae_confusion.png` | macierz pomyłek autoencodera (p99) z podziałem na typ ataku |
| `ae_training_curve.png` | krzywe uczenia |
| `e1_vs_e2_recall.png` | recall na atak: RF (atak znany) vs AE (bez ataków w treningu), z CI 95% |
| `e3_zero_day_recall.png` | E3: recall nieznanego ataku, RF vs AE, z CI 95% |
| `e3_confusion.png` | E3: macierze pomyłek RF i AE dla obu ataków pominiętych w treningu |
| `e3_roc_rf_vs_ae.png` | E3: ROC nieznany atak vs ruch normalny – zdolność rankingu niezależna od progu |
| `timing.png` | czas treningu i predykcji |

### Zestawienie wyników (zbiór testowy; w nawiasach CI 95%)

| Metoda | Accuracy | Precision (atak) | Recall (atak) | F1 (atak) | FPR | Trening [s] | Predykcja [s] |
|---|---|---|---|---|---|---|---|
| Random Forest (binarny) | 0,9999 | 0,9992 | 0,9993 | 0,9992 [0,9990; 0,9995] | 0,0001 | 51 | 0,2 |
| Autoencoder (próg p99) | 0,9731 | 0,8840 | 0,7923 | 0,8357 [0,8323; 0,8392] | 0,0098 | 271 | 0,6 |
| Autoencoder (próg oracle) | 0,9764 | 0,9328 | 0,7826 | 0,8511 [0,8479; 0,8544] | 0,0053 | 271 | 0,6 |

E3 – ten sam zbiór testowy dla obu modeli:

| Atak nieznany | Model | Recall nieznanego ataku | FPR | AUC nieznany atak vs Benign |
|---|---|---|---|---|
| DoS Hulk (n = 172 554) | Random Forest | 0,0000 | 0,0000 | 0,501 |
| DoS Hulk | Autoencoder p99 | 0,8208 [0,8190; 0,8227] | 0,0098 | 0,982 |
| FTP-Patator (n = 5 927) | Random Forest | 0,0000 | 0,0001 | 0,504 |
| FTP-Patator | Autoencoder p99 | 0,0019 [0,0008; 0,0031] | 0,0098 | 0,941 |

Pełna wersja (z wariantem oracle i miarą MSE): `results/summary.md` oraz `results/tables/e3_zero_day.csv`.

### Interpretacja
- Przy ataku znanym z treningu Random Forest jest wyraźnie lepszy (F1 0,999 vs 0,84, przedziały ufności rozłączne); autoencoder płaci za brak etykiet.
- Przy ataku nieznanym sytuacja się odwraca. Wynik RF dla nieznanego ataku jest **na poziomie losowym** (AUC ≈ 0,50 – model nie potrafi nawet uszeregować nowego ataku wyżej niż ruchu normalnego). Autoencoder ma AUC 0,98 (DoS Hulk) i 0,94 (FTP-Patator).
- Dla FTP-Patator problemem jest próg, nie ranking: AUC 0,94, ale skupisko wyników FTP-Patator leży poniżej progu p99. Atak jest wykrywany dopiero przy p90 (FPR ≈ 10%) – widać to na `e2_ae_threshold_sweep.png`.
- Ok. 27% ataków autoencoder wykrywa przy FPR 10⁻⁵ (skupisko DoS Hulk o wyniku ~10⁵–10⁶ na `e2_ae_error_distribution.png`); dalszy wzrost recall wymaga FPR rzędu 10⁻³–10⁻² (`e2_ae_roc.png`).
- Random Forest jest na granicy możliwości (F1 0,999), więc nie był dalej strojony; wynik E1 jest dodatkowo zawyżony przez losowy podział po przepływach (zob. sekcja 3).
- Autoencoder jest wolniejszy w treningu niż Random Forest (ok. 4,5 min vs 1 min), ale predykcja całego zbioru testowego trwa < 1 s (ok. 2 µs na przepływ).
- Ograniczenia: jedno uruchomienie treningu (seed 42) – przedziały ufności obejmują tylko zmienność zbioru testowego; strojenie architektury AE częściowo korzystało z etykiet walidacyjnych (zob. sekcja 4).
- Odstępstwo od planu: plan zakładał notatnik Jupyter i seaborn – projekt zrealizowano jako skrypty Pythona (łatwiejsze testowanie i wersjonowanie) z matplotlib.

### Testy automatyczne (`tests/`, pytest)

`python -m pytest` uruchamia (konfiguracja w `pyproject.toml`) pięć grup testów:
- `test_cleaning.py` – `clean_data` na ręcznie zbudowanej ramce, w której znany jest los każdego wiersza: NaN/Inf, wartości ujemne, wartownik `-1` → 0 + flaga, sprzeczne etykiety, duplikaty, kolumny stałe, naprawa kodowania etykiet.
- `test_preprocessing.py` – podziały rozłączne, kompletne, warstwowe i deterministyczne. Atak pominięty w E3 nie trafia do train/val, a wszystkie jego przepływy trafiają do testu. Skaler jest dopasowany wyłącznie do treningu (transformacja nie zmienia jego parametrów), cechy skorelowane są usuwane, a selekcja top-k wymaga etykiet.
- `test_metrics.py` – miary z `evaluate.py` porównane ze scikit-learn i z wartościami liczonymi ręcznie; bootstrap jest deterministyczny, zachowuje liczność, a przedział zawiera wartość punktową i zwęża się wraz z rozmiarem próby.
- `test_artifacts.py` (znacznik `artifacts`) – niezmienniki wygenerowanych danych:
  - macierze są skończone, typu float32 i mają schemat zgodny z `features.json`;
  - autoencoder jest trenowany tylko na Benign;
  - liczności podziałów są zgodne z sekcją 2;
  - zbiory testowe RF i AE są identyczne;
  - **zapisany model RF odtwarza zapisaną macierz pomyłek**;
  - schematy i spójność tabel CSV są poprawne.
- `test_report.py` – wygenerowane fragmenty sprawozdania (`docs_pl/report/latex/generated/`) są zgodne z aktualnymi tabelami wyników, każde makro liczbowe użyte w `report_pl.tex` jest zdefiniowane i żadne nie „połyka” następującej spacji.

Na świeżym klonie (`dataset/` jest poza gitem) testy wymagające danych i modeli są pomijane (`skip`), a nie zgłaszane jako błąd. Testy tabel w `results/tables/` (śledzonych w repozytorium) wykonują się normalnie. `python -m pytest -m "not artifacts"` uruchamia same testy jednostkowe (< 1 s).

## 6. Sprawozdanie końcowe (`docs_pl/report/latex/`)

Sprawozdanie w języku polskim (LaTeX, pdfLaTeX): `report_pl.tex` → `report_pl.pdf`. Wykresy są dołączane bezpośrednio z `results/figures/` (bez kopiowania), a wszystkie tabele wyników i liczby w tekście pochodzą z plików `generated/*.tex`, generowanych z `results/tables/*.csv` przez `src/reporting/report_tables.py`. Test `tests/test_report.py` kończy się niepowodzeniem, jeśli wygenerowane pliki nie odpowiadają aktualnym tabelom wyników.

```
python -m src.reporting.report_tables
cd docs_pl/report/latex && pdflatex report_pl.tex && pdflatex report_pl.tex   # dwa przebiegi: spis treści i odwołania
```
