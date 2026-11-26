# MSIwC_Project

Projekt przygotowuje dane ze zbioru CIC-IDS2017 do uczenia modeli wykrywania ataków sieciowych (Random Forest oraz autoencoder, w tym test zero-day). Dane (`*-no-metadata.parquet`) należy umieścić w katalogu `dataset/`.

Uruchomienie (z katalogu głównego projektu):

```
pip install -r requirements.txt
python src/data_prep.py        # czyszczenie  -> dataset/processed/cicids2017_clean.parquet
python src/preprocessing.py    # pre-processing, podziały -> dataset/processed/e*/
python src/random_forest.py    # Random Forest (E1, E3) -> dataset/processed/results/
python src/autoencoder.py      # autoencoder (E2, E3) -> dataset/processed/results/ae_*
```

## 1. Czyszczenie danych (`src/data_prep.py`)

Wczytuje osiem plików Parquet, dodaje kolumnę `Day`, łączy je w jeden zbiór i ujednolica etykiety (naprawa kodowania `Web Attack`, grupowanie w rodziny w kolumnie `Category`, flaga `is_attack`). Następnie:

- usuwa wiersze z NaN/Inf,
- usuwa kolumny stałe, puste i zduplikowane matematycznie (np. `Subflow *`, `Packet Length Variance`),
- usuwa wiersze z niemożliwymi wartościami ujemnymi (błąd CICFlowMeter),
- zamienia wartość `-1` w `Init Fwd/Bwd Win Bytes` na `0` i dodaje flagi `... Missing`,
- usuwa wiersze o identycznych cechach, a różnych etykietach (sprzeczne),
- usuwa duplikaty po cechach w całym zbiorze (ten sam przepływ nie trafi jednocześnie do train i test).

Wynik: 2 228 430 wierszy, 65 kolumn.

## 2. Pre-processing (`src/preprocessing.py`)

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

## 3. Metoda prosta: Random Forest (`src/random_forest.py`)

Uczenie nadzorowane na tablicach z `src/preprocessing.py`. Dla każdego eksperymentu trenowane są dwa modele (`RandomForestClassifier`, 100 drzew, `n_jobs=-1`, seed 42): **binarny** (Benign / Attack) i **wieloklasowy** (Benign / DoS Hulk / FTP-Patator). Jedyny hiperparametr dobierany na zbiorze walidacyjnym (wg macro-F1) to `class_weight` ∈ {brak, `balanced_subsample`} – wybrane w niezbalansowanej klasie FTP-Patator (~0,3% danych). Wyniki raportowane są wyłącznie na zbiorze testowym.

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

## 4. Metoda zaawansowana: autoencoder (`src/autoencoder.py`)

Uczenie bez nadzoru (TensorFlow/Keras, CPU). Sieć gęsta 39 → 32 → 16 → 8 → 16 → 32 → 39 (ReLU, wyjście sigmoid, strata MSE, Adam, batch 512, EarlyStopping + ReduceLROnPlateau, seed 42; 3 919 parametrów) trenowana **wyłącznie na ruchu `Benign`** z `e2_ae/train.npz` (1 324 680 przepływów). Walidacja w trakcie treningu używa tylko ruchu normalnego ze zbioru walidacyjnego. Przepływ jest uznawany za atak, gdy błąd rekonstrukcji (MSE) przekracza próg. Żaden atak nie jest używany w treningu, więc w testach każdy atak jest dla modelu „zero-day". Trening: 40 epok, ok. 2 min; predykcja całego zbioru testowego ok. 1 s.

Próg wyznaczany jest na zbiorze walidacyjnym:
- **podstawowy (bez nadzoru):** 99. percentyl błędu rekonstrukcji ruchu normalnego (próg 1,42·10⁻², FPR ≈ 1%),
- **referencyjny („oracle"):** próg maksymalizujący F1 na walidacji (wymaga etykiet ataków, więc jest tylko górną granicą).

Wyniki w `dataset/processed/results/ae_metrics.json` (+ `ae_model.keras`, `ae_test_errors.npz`).

### E2 – detekcja obu ataków jako anomalii (test: 310 633 przepływy)

| Próg | Accuracy | Precision | Recall | F1 | FPR | Recall DoS Hulk | Recall FTP-Patator |
|---|---|---|---|---|---|---|---|
| p99 (podstawowy) | 0,954 | 0,849 | 0,571 | 0,682 | 0,010 | 0,590 | 0,001 |
| oracle (maks. F1 na walidacji) | 0,970 | 0,851 | 0,797 | 0,823 | 0,013 | 0,824 | 0,001 |

ROC AUC (niezależne od progu): 0,966.

Wpływ progu (percentyl błędu ruchu normalnego na walidacji):

| Percentyl | Precision | Recall | F1 | FPR | Recall DoS Hulk | Recall FTP-Patator |
|---|---|---|---|---|---|---|
| 90 | 0,459 | 0,901 | 0,608 | 0,100 | 0,920 | 0,335 |
| 95 | 0,611 | 0,829 | 0,703 | 0,050 | 0,857 | 0,006 |
| 97 | 0,724 | 0,815 | 0,767 | 0,029 | 0,843 | 0,001 |
| 98 | 0,799 | 0,814 | 0,806 | 0,019 | 0,841 | 0,001 |
| 99 | 0,849 | 0,571 | 0,682 | 0,010 | 0,590 | 0,001 |
| 99,5 | 0,855 | 0,301 | 0,445 | 0,005 | 0,311 | 0,000 |
| 99,9 | 0,965 | 0,293 | 0,450 | 0,001 | 0,303 | 0,000 |

Zaostrzanie progu zwiększa precyzję, ale recall spada skokowo między p98 a p99 – duża część przepływów DoS Hulk ma błąd rekonstrukcji tuż poniżej górnych percentyli ruchu normalnego (rozkłady częściowo się pokrywają).

### E3 – zero-day (ten sam model, test z całym pominiętym atakiem)

Autoencoder nie widział ataków w treningu, więc ten sam model jest oceniany na zbiorach testowych z `e3_*_ae/test.npz`. Dla porównania wynik Random Forest trenowanego bez danego ataku (sekcja 3):

| Atak nieznany modelowi | Autoencoder p99 (recall / F1 binarny) | Autoencoder oracle (recall / F1) | Random Forest (recall / F1 macro) |
|---|---|---|---|
| DoS Hulk | 0,590 / 0,732 | 0,825 / 0,891 | 0,000 / 0,389 |
| FTP-Patator | 0,001 / 0,614 | 0,001 / 0,750 | 0,000 / 0,943 |

(F1 w kolumnach autoencodera to F1 klasy „Attack" na zbiorze testowym całego E3, w kolumnie Random Forest – F1 macro; miary nie są wprost porównywalne, dlatego głównym porównaniem jest recall na nieznanym ataku.)

### Wnioski
- Hipoteza robocza potwierdza się dla **DoS Hulk**: Random Forest nie wykrywa go wcale, a autoencoder 59–82% (zależnie od progu) przy FPR ≈ 1–1,3%.
- **FTP-Patator** pozostaje niewykryty (recall ≈ 0,1%; 34% dopiero przy progu p90 i FPR 10%): pojedyncze próby logowania są statystycznie podobne do krótkich, normalnych przepływów, więc błąd rekonstrukcji jest niski. To ograniczenie podejścia opartego tylko na statystykach przepływu, nie kwestia dostrojenia progu.
- Dobór progu jest kluczowy i jego wynik jest niemonotoniczny wobec percentyla; próg oracle wymaga etykiet i nie jest w pełni „bez nadzoru".
- Nie przeprowadzono strojenia architektury (jedna konfiguracja); wyniki pochodzą z jednego uruchomienia (seed 42).
