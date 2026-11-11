# MSIwC_Project

Projekt przygotowuje dane ze zbioru CIC-IDS2017 do uczenia modeli wykrywania ataków sieciowych. Moduł `src/data_prep.py` wczytuje osiem plików Parquet (`*-no-metadata.parquet`) z katalogu `dataset/`, dodaje kolumnę `Day` z dniem tygodnia i łączy je w jeden zbiór. Etykiety są ujednolicane i grupowane w rodziny ataków (np. DoS Hulk/GoldenEye/slowloris → `DoS`, FTP-/SSH-Patator → `BruteForce`), a kolumna `is_attack` oznacza cały ruch niebędący `Benign`. Czyszczenie obejmuje usunięcie wierszy z NaN/Inf, kolumn pustych i zduplikowanych matematycznie (np. `Subflow *`, `Packet Length Variance`), stałych kolumn oraz duplikatów wierszy.

Uruchomienie: umieść pliki danych w `dataset/` i wykonaj `python src/data_prep.py` z katalogu głównego projektu.