"""
Opis problemu:
    Klasyfikacja danych z wykorzystaniem drzewa decyzyjnego (Decision Tree)
    oraz maszyny wektorów nośnych (SVM) dla dwóch zbiorów danych:
    Ionosphere oraz Rice (Cammeo and Osmancik). Program realizuje wizualizację danych,
    porównanie kryteriów podziału (Gini vs Entropy) i głębokości drzewa,
    porównanie różnych funkcji jądra (kernel) i parametrów w SVM,
    obliczenie metryk jakości klasyfikacji oraz predykcję dla przykładowych danych.

Autorzy:
    Michał Kujawa
    Łukasz Dahm

Instrukcja użycia:
    1. Zainstaluj wymagane biblioteki:
       pip install -r requirements.txt
    2. Umieść pliki 'ionosphere.csv' oraz 'rice.csv' w katalogu ze skryptem.
    3. Uruchom skrypt poleceniem:
       python klasyfikacja.py
    4. Wykresy zostaną zapisane jako pliki PNG w katalogu roboczym,
       a metryki i wyniki predykcji zostaną wyświetlone w konsoli.

Źródła danych i referencje:
    - Zbiór 1 (Ionosphere):
      https://archive.ics.uci.edu/ml/machine-learning-databases/ionosphere/ionosphere.data
    - Zbiór 2 (Rice - Cammeo and Osmancik, UCI Machine Learning Repository):
      https://archive.ics.uci.edu/dataset/545/rice+cammeo+and+osmancik
    
"""

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


def wczytaj_ionosphere(sciezka: str) -> tuple[pd.DataFrame, pd.Series]:
    """Wczytuje zbiór danych Ionosphere z pliku CSV (bez nagłówka).

    Args:
        sciezka: Ścieżka do pliku ionosphere.csv.

    Returns:
        Krotka (X, y), gdzie X to ramka cech, a y to etykiety klas ('g', 'b').
    """
    df = pd.read_csv(sciezka, header=None)
    nazwy_kolumn = [f"f{i}" for i in range(df.shape[1] - 1)] + ["Class"]
    df.columns = nazwy_kolumn
    X = df.drop(columns=["Class"])
    y = df["Class"]
    return X, y


def wczytaj_rice(sciezka: str) -> tuple[pd.DataFrame, pd.Series]:
    """Wczytuje zbiór danych Rice (Cammeo and Osmancik) z pliku CSV (z nagłówkiem).

    Args:
        sciezka: Ścieżka do pliku rice.csv.

    Returns:
        Krotka (X, y), gdzie X to ramka cech, a y to etykiety klas ('Cammeo', 'Osmancik').
    """
    df = pd.read_csv(sciezka)
    X = df.drop(columns=["Class"])
    y = df["Class"]
    return X, y


def wizualizuj_dane(
    X: pd.DataFrame,
    y: pd.Series,
    nazwa_zbioru: str,
    plik_wyjsciowy: str,
) -> None:
    """Tworzy i zapisuje przykładową wizualizację 2D zbioru danych.

    Dla zbioru Rice rysuje wykres rozrzutu cech Area i Perimeter.
    Dla zbiorów wielowymiarowych (np. Ionosphere) stosuje redukcję wymiaru PCA do 2D.

    Args:
        X: Ramka danych z cechami.
        y: Seria z etykietami klas.
        nazwa_zbioru: Nazwa zbioru wyświetlana w tytule wykresu.
        plik_wyjsciowy: Nazwa pliku PNG do zapisu wykresu.
    """
    plt.figure(figsize=(8, 5))

    if "Area" in X.columns and "Perimeter" in X.columns:
        x_os, y_os = X["Area"], X["Perimeter"]
        etykieta_x, etykieta_y = "Area", "Perimeter"
    else:
        skaler = StandardScaler()
        pca = PCA(n_components=2, random_state=42)
        dane_2d = pca.fit_transform(skaler.fit_transform(X))
        x_os, y_os = dane_2d[:, 0], dane_2d[:, 1]
        etykieta_x = f"PCA 1 ({pca.explained_variance_ratio_[0]:.1%} wariancji)"
        etykieta_y = f"PCA 2 ({pca.explained_variance_ratio_[1]:.1%} wariancji)"

    for klasa in y.unique():
        maska = y == klasa
        plt.scatter(
            x_os[maska],
            y_os[maska],
            label=str(klasa),
            alpha=0.7,
            edgecolors="k",
            linewidths=0.4,
        )

    plt.title(f"Wizualizacja danych: {nazwa_zbioru}")
    plt.xlabel(etykieta_x)
    plt.ylabel(etykieta_y)
    plt.legend(title="Klasa")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(plik_wyjsciowy, dpi=150)
    plt.close()


def ocen_model(model, X_test: pd.DataFrame, y_test: pd.Series, nazwa_modelu: str) -> float:
    """Oblicza i wyświetla metryki jakości klasyfikacji dla podanego modelu.

    Args:
        model: Wytrenowany klasyfikator zgodny z API scikit-learn.
        X_test: Zbiór testowy cech.
        y_test: Rzeczywiste etykiety zbioru testowego.
        nazwa_modelu: Nazwa modelu wyświetlana w raporcie.

    Returns:
        Dokładność (accuracy) modelu na zbiorze testowym.
    """
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"\n--- {nazwa_modelu} ---")
    print(f"Dokładność (Accuracy): {acc:.4f}")
    print("Macierz pomyłek (Confusion Matrix):")
    print(confusion_matrix(y_test, y_pred))
    print("Raport klasyfikacji:")
    print(classification_report(y_test, y_pred, digits=4))
    return acc


def porownaj_drzewa(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> DecisionTreeClassifier:
    """Trenuje i porównuje drzewa decyzyjne dla kryteriów Gini i Entropy oraz różnych głębokości.

    Args:
        X_train: Cechy treningowe.
        X_test: Cechy testowe.
        y_train: Etykiety treningowe.
        y_test: Etykiety testowe.

    Returns:
        Najlepszy wytrenowany klasyfikator DecisionTreeClassifier.
    """
    print("\n[Drzewo decyzyjne - porównanie Gini vs Entropy i głębokości]")
    konfiguracje = [
        ("gini", 3),
        ("gini", 5),
        ("gini", None),
        ("entropy", 3),
        ("entropy", 5),
        ("entropy", None),
    ]

    najlepszy_model = None
    najlepsze_acc = -1.0
    najlepszy_opis = ""

    for kryterium, glebokosc in konfiguracje:
        dt = DecisionTreeClassifier(
            criterion=kryterium,
            max_depth=glebokosc,
            random_state=42,
        )
        dt.fit(X_train, y_train)
        acc = accuracy_score(y_test, dt.predict(X_test))
        gleb_tekst = str(glebokosc) if glebokosc is not None else "brak limitu"
        print(f"  criterion={kryterium:<7} | max_depth={gleb_tekst:<11} -> Accuracy: {acc:.4f}")

        if acc > najlepsze_acc:
            najlepsze_acc = acc
            najlepszy_model = dt
            najlepszy_opis = f"Decision Tree (criterion={kryterium}, max_depth={gleb_tekst})"

    ocen_model(najlepszy_model, X_test, y_test, f"Najlepsze {najlepszy_opis}")
    return najlepszy_model


def porownaj_jadra_svm(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> Pipeline:
    """Trenuje i porównuje klasyfikatory SVM z różnymi funkcjami jądra i parametrami.

    Args:
        X_train: Cechy treningowe.
        X_test: Cechy testowe.
        y_train: Etykiety treningowe.
        y_test: Etykiety testowe.

    Returns:
        Najlepszy wytrenowany potok (StandardScaler + SVC).
    """
    print("\n[SVM - porównanie różnych funkcji jądra (kernel) i parametrów]")
    konfiguracje = [
        {"kernel": "linear", "C": 0.1},
        {"kernel": "linear", "C": 1.0},
        {"kernel": "linear", "C": 10.0},
        {"kernel": "rbf", "C": 1.0, "gamma": "scale"},
        {"kernel": "rbf", "C": 10.0, "gamma": "scale"},
        {"kernel": "rbf", "C": 1.0, "gamma": 0.01},
        {"kernel": "rbf", "C": 1.0, "gamma": 1.0},
        {"kernel": "poly", "C": 1.0, "degree": 2, "gamma": "scale"},
        {"kernel": "poly", "C": 1.0, "degree": 3, "gamma": "scale"},
        {"kernel": "sigmoid", "C": 1.0, "gamma": "scale"},
    ]

    najlepszy_model = None
    najlepsze_acc = -1.0
    najlepsze_parametry = {}

    for params in konfiguracje:
        model = Pipeline([
            ("scaler", StandardScaler()),
            ("svm", SVC(**params, random_state=42)),
        ])
        model.fit(X_train, y_train)
        acc = accuracy_score(y_test, model.predict(X_test))
        print(f"  {str(params):<55} -> Accuracy: {acc:.4f}")

        if acc > najlepsze_acc:
            najlepsze_acc = acc
            najlepszy_model = model
            najlepsze_parametry = params

    ocen_model(najlepszy_model, X_test, y_test, f"Najlepszy SVM ({najlepsze_parametry})")
    return najlepszy_model


def klasyfikuj_przyklad(
    dt_model: DecisionTreeClassifier,
    svm_model: Pipeline,
    probka: pd.DataFrame,
    nazwa_zbioru: str,
) -> None:
    """Wywołuje wytrenowane klasyfikatory dla przykładowych danych wejściowych.

    Args:
        dt_model: Wytrenowany model drzewa decyzyjnego.
        svm_model: Wytrenowany model SVM.
        probka: Ramka z przykładowym rekordem (lub rekordami) wejściowym.
        nazwa_zbioru: Nazwa zbioru danych.
    """
    pred_dt = dt_model.predict(probka)
    pred_svm = svm_model.predict(probka)

    print(f"\n[Predykcja dla przykładowych danych - {nazwa_zbioru}]")
    print(f"  Drzewo decyzyjne przewidziało klasę: {list(pred_dt)}")
    print(f"  SVM przewidział klasę:               {list(pred_svm)}")


def analizuj_zbior(
    nazwa: str,
    X: pd.DataFrame,
    y: pd.Series,
    probka: pd.DataFrame,
    plik_wykresu: str,
) -> None:
    """Przeprowadza pełny proces analizy, wizualizacji, treningu i oceny dla jednego zbioru.

    Args:
        nazwa: Nazwa zbioru danych.
        X: Ramka cech.
        y: Seria etykiet klas.
        probka: Przykładowe dane wejściowe do klasyfikacji.
        plik_wykresu: Nazwa pliku PNG dla wykresu.
    """
    print("=" * 75)
    print(f"ANALIZA ZBIORU: {nazwa} (próbek: {len(X)}, cech: {X.shape[1]})")
    print("=" * 75)

    wizualizuj_dane(X, y, nazwa, plik_wykresu)
    print(f"Zapisano wykres: {plik_wykresu}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    dt_model = porownaj_drzewa(X_train, X_test, y_train, y_test)
    svm_model = porownaj_jadra_svm(X_train, X_test, y_train, y_test)
    klasyfikuj_przyklad(dt_model, svm_model, probka, nazwa)


def main() -> None:
    """Główna funkcja uruchamiająca klasyfikację dla zbiorów Ionosphere i Rice."""
    X_iono, y_iono = wczytaj_ionosphere("ionosphere.csv")
    probka_iono = pd.DataFrame(
        [[
            1, 0, 0.99, -0.05, 0.85, 0.02, 0.83, -0.37, 1.0, 0.03,
            0.85, -0.17, 0.59, -0.44, 0.60, -0.38, 0.84, -0.38, 0.58, -0.32,
            0.56, -0.29, 0.36, -0.47, 0.56, -0.51, 0.41, -0.46, 0.21, -0.34,
            0.42, -0.54, 0.18, -0.45,
        ]],
        columns=X_iono.columns,
    )
    analizuj_zbior("Ionosphere", X_iono, y_iono, probka_iono, "wykres_ionosphere.png")

    X_rice, y_rice = wczytaj_rice("rice.csv")
    probka_rice = pd.DataFrame(
        [
            [14500, 495.0, 210.0, 88.5, 0.905, 14850, 0.64],
            [11200, 425.0, 174.0, 84.0, 0.875, 11450, 0.67],
        ],
        columns=X_rice.columns,
    )
    analizuj_zbior("Rice (Cammeo and Osmancik)", X_rice, y_rice, probka_rice, "wykres_rice.png")


if __name__ == "__main__":
    main()
