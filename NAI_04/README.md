# Klasyfikacja danych z użyciem Drzewa Decyzyjnego i SVM

**Autorzy:**
Michał Kujawa
Łukasz Dahm

## Opis projektu

Projekt realizuje klasyfikację binarną na dwóch zbiorach danych z wykorzystaniem algorytmów **Decision Tree** (drzewo decyzyjne) oraz **SVM** (Support Vector Machine). Program obejmuje:

- wizualizację danych (wykresy PNG),
- porównanie kryteriów podziału (`gini` vs `entropy`) oraz głębokości drzewa decyzyjnego (`max_depth`),
- porównanie różnych funkcji jądra (`linear`, `rbf`, `poly`, `sigmoid`) i parametrów (`C`, `gamma`, `degree`) w SVM,
- wyznaczenie metryk klasyfikacji (`Accuracy`, `Precision`, `Recall`, `F1-score`, `Confusion Matrix`),
- klasyfikację przykładowych danych wejściowych.

## Wykorzystane zbiory danych

| Zbiór danych                   | Liczba próbek | Liczba cech | Klasy                              | Źródło (link)                                                                                                    |
| :----------------------------- | :-----------: | :---------: | :--------------------------------- | :--------------------------------------------------------------------------------------------------------------- |
| **Ionosphere**                 |      351      |     34      | `g` (225), `b` (126)               | [Machine Learning Mastery](https://archive.ics.uci.edu/ml/machine-learning-databases/ionosphere/ionosphere.data) |
| **Rice (Cammeo and Osmancik)** |     3810      |      7      | `Cammeo` (1630), `Osmancik` (2180) | [UCI Machine Learning Repository – Rice](https://archive.ics.uci.edu/dataset/545/rice+cammeo+and+osmancik)       |

## Instrukcja uruchomienia

1. Zainstaluj wymagane pakiety:
   ```bash
   pip install -r requirements.txt
   ```
2. Umieść pliki `ionosphere.csv` (bez nagłówka) oraz `rice.csv` (z nagłówkiem i kolumną `Class`) w katalogu ze skryptem.
3. Uruchom program:
   ```bash
   python klasyfikacja.py
   ```
4. Wykresy zapiszą się w katalogu roboczym jako `wykres_ionosphere.png` i `wykres_rice.png`, a metryki oraz predykcje zostaną wypisane w konsoli.

## Wizualizacja danych

Dla 34-wymiarowego zbioru **Ionosphere** wykonano rzutowanie do 2D za pomocą PCA (po standaryzacji), natomiast dla zbioru **Rice** zestawiono dwie kluczowe cechy geometryczne ziaren: `Area` i `Perimeter`.

![Wizualizacja danych - Ionosphere](wykres_ionosphere.png)

![Wizualizacja danych - Rice](wykres_rice.png)

## Wyniki klasyfikacji

Zbiory zostały podzielone w kodzie na część treningową (80%) i testową (20%) z zachowaniem proporcji klas (`stratify=y`, `random_state=42`). Dla modeli SVM zastosowano standaryzację cech (`StandardScaler`) wewnątrz `Pipeline`.

### Drzewo decyzyjne – wpływ kryterium (`gini` vs `entropy`) i głębokości (`max_depth`)

| Kryterium | `max_depth` | Ionosphere (Accuracy) | Rice (Accuracy) |
| :-------- | :---------: | :-------------------: | :-------------: |
| `gini`    |      3      |      **0.9296**       |     0.9160      |
| `gini`    |      5      |        0.9155         |     0.9081      |
| `gini`    | brak limitu |        0.9014         |     0.8976      |
| `entropy` |      3      |        0.9155         |   **0.9199**    |
| `entropy` |      5      |      **0.9296**       |     0.9160      |
| `entropy` | brak limitu |        0.9155         |     0.8924      |

### SVM – porównanie funkcji jądra (`kernel`) i parametrów

| Kernel    | Parametry                        | Ionosphere (Accuracy) | Rice (Accuracy) |
| :-------- | :------------------------------- | :-------------------: | :-------------: |
| `linear`  | `C=0.1`                          |        0.9437         |     0.9160      |
| `linear`  | `C=1.0`                          |        0.8873         |   **0.9186**    |
| `linear`  | `C=10.0`                         |        0.8592         |   **0.9186**    |
| `rbf`     | `C=1.0, gamma='scale'`           |        0.9577         |     0.9108      |
| `rbf`     | `C=10.0, gamma='scale'`          |        0.9437         |     0.9108      |
| `rbf`     | `C=1.0, gamma=0.01`              |      **0.9718**       |     0.9160      |
| `rbf`     | `C=1.0, gamma=1.0`               |        0.6761         |     0.9160      |
| `poly`    | `C=1.0, degree=2, gamma='scale'` |        0.8592         |     0.7139      |
| `poly`    | `C=1.0, degree=3, gamma='scale'` |        0.7606         |     0.8924      |
| `sigmoid` | `C=1.0, gamma='scale'`           |        0.9014         |     0.8465      |

### Zestawienie najlepszych modeli

| Zbiór          | Model                                    |  Accuracy  |  Macro F1  | Macierz pomyłek          |
| :------------- | :--------------------------------------- | :--------: | :--------: | :----------------------- |
| **Ionosphere** | Decision Tree (`gini`, `max_depth=3`)    |   0.9296   |   0.9235   | `[[23, 2], [3, 43]]`     |
| **Ionosphere** | SVM (`rbf`, `C=1.0`, `gamma=0.01`)       | **0.9718** | **0.9685** | `[[23, 2], [0, 46]]`     |
| **Rice**       | Decision Tree (`entropy`, `max_depth=3`) | **0.9199** | **0.9174** | `[[283, 43], [18, 418]]` |
| **Rice**       | SVM (`linear`, `C=1.0`)                  |   0.9186   |   0.9165   | `[[289, 37], [25, 411]]` |

## Predykcja dla przykładowych danych

W funkcji `main()` oba najlepsze modele zostały wywołane dla ręcznie przygotowanych próbek wejściowych:

- **Ionosphere** (1 próbka o 34 cechach sygnału radarowego):
  - Decision Tree: `['g']`
  - SVM: `['g']`
- **Rice** (2 próbki: większe ziarno o `Area=14500` oraz mniejsze o `Area=11200`):
  - Decision Tree: `['Cammeo', 'Osmancik']`
  - SVM: `['Cammeo', 'Osmancik']`

Oba klasyfikatory dały w pełni spójne predykcje dla obu zbiorów.

## Podsumowanie i wnioski

### Wpływ funkcji jądra i parametrów SVM

- **Dopasowanie jądra do struktury danych:** Wybór jądra wyraźnie zależy od charakterystyki zbioru. Dla wielowymiarowego zbioru **Ionosphere** (34 cechy) zależności między klasami są nieliniowe, dlatego najlepiej sprawdziło się jądro `rbf` (`0.9718` – tylko 2 pomyłki na 71 próbek testowych). Z kolei dla **Rice** (7 cech geometrycznych) klasy są dobrze separowalne liniowo, więc najwyższy wynik osiągnęło jądro `linear` (`0.9186`).
- **Parametr `gamma` (w jądrze `rbf`):** Określa zasięg wpływu pojedynczej próbki treningowej. Na małym i wielowymiarowym zbiorze **Ionosphere** zbyt duża wartość (`gamma=1.0`) wywołała silne przeuczenie i spadek dokładności z `0.9718` (przy `gamma=0.01`) do zaledwie `0.6761`. Na większym, 7-wymiarowym zbiorze **Rice** jądro `rbf` było znacznie bardziej stabilne (`0.9108–0.9160`).
- **Parametr `C`:** Reguluje karę za błędnie sklasyfikowane punkty (kompromis między szerokością marginesu a dopasowaniem do danych treningowych). Na **Ionosphere** przy jądrze liniowym podnoszenie `C` z `0.1` do `10.0` pogarszało wynik (`0.9437` -> `0.8592`) z powodu dopasowywania się do szumu. Na **Rice** zwiększenie `C` z `0.1` do `1.0` nieznacznie poprawiło wynik (`0.9160` -> `0.9186`), a dalszy wzrost do `10.0` nie zmienił już dokładności.
- **Jądra `poly` i `sigmoid`:** Na obu zbiorach wypadały słabiej niż `rbf` i `linear`. Szczególnie widoczne jest to dla `poly` stopnia 2 na **Rice** (`0.7139`) oraz stopnia 3 na **Ionosphere** (`0.7606`), a także dla jądra `sigmoid` na **Rice** (`0.8465`).

### Drzewo decyzyjne vs SVM

- Na zbiorze **Ionosphere** wyraźnie lepiej wypadł **SVM** (`0.9718` vs `0.9296`), natomiast na zbiorze **Rice** oba modele osiągnęły niemal identyczny poziom, z minimalną przewagą płytkiego **drzewa decyzyjnego** (`0.9199` vs `0.9186` – różnica jednej próbki na 762).
- Na obu zbiorach wyraźnie widać przeuczenie przy braku limitu głębokości drzewa – zgodnie z wnioskami z artykułu Ulqinaku i Ktony. Ograniczenie głębokości do `max_depth=3` dawało najlepszą generalizację, podczas gdy pełne rozrastanie drzewa pogarszało wynik na zbiorze testowym (na **Rice** spadek z `0.9199` do `0.8924` dla `entropy` oraz z `0.9160` do `0.8976` dla `gini`). Różnice między `gini` a `entropy` były niewielkie: dla Ionosphere lekko lepsze okazało się `gini` przy `max_depth=3`, a dla Rice – `entropy`.

## Referencje

- I. Cinar, M. Koklu, _Classification of Rice Varieties Using Artificial Intelligence Methods_, International Journal of Intelligent Systems and Applications in Engineering, vol. 7, no. 3, pp. 188–194, 2019, https://doi.org/10.18201/ijisae.2019355381

- M. Ulqinaku, A. Ktona, _Analysis of Depth of Entropy and GINI Index Based Decision Trees for Predicting Diabetes_, https://jns.edu.al/wp-content/uploads/2024/01/M.UlqinakuA.Ktona-FINAL.pdf
