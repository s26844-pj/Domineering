"""Zadanie 1: Klasyfikacja zbioru Rice (Cammeo i Osmancik).

Skrypt porównuje skuteczność trzech modeli klasyfikacji:
1. Drzewa decyzyjnego (Decision Tree),
2. Maszyny wektorów nośnych (SVM z jądrem RBF),
3. Sieci neuronowej MLP (TensorFlow / Keras).

Dla SVM oraz sieci neuronowej cechy są standaryzowane (StandardScaler dopasowany
wyłącznie na zbiorze treningowym). Logi i wykresy zapisywane są w folderze results/.

Autorzy: Michał Kujawa, Łukasz Dahm
Instrukcja użycia:
    pip install -r requirements.txt
    python task1_rice.py
    (Wymaga pliku rice.csv w katalogu głównym projektu.)
Referencje: Zbiór Rice (Cammeo and Osmancik) – plik rice.csv.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

SEED = 42
DATA_PATH = Path("rice.csv")
RESULTS_DIR = Path("results")


def log_message(message: str, log_lines: list[str]) -> None:
    """Wypisuje komunikat w konsoli i zapisuje go do bufora logów.

    Args:
        message: Treść komunikatu.
        log_lines: Lista przechowująca linie do zapisu w pliku tekstowym.
    """
    print(message)
    log_lines.append(message)


def load_and_prepare_data(csv_path: Path):
    """Wczytuje zbiór Rice, koduje etykiety oraz dzieli i skaluje dane.

    Args:
        csv_path: Ścieżka do pliku rice.csv.

    Returns:
        Krotka zawierająca zbiory treningowe i testowe (surowe oraz przeskalowane)
        wraz z nazwami klas.
    """
    df = pd.read_csv(csv_path)
    X = df.drop(columns=["Class"]).values
    y_raw = df["Class"].values

    encoder = LabelEncoder()
    y = encoder.fit_transform(y_raw)
    class_names = list(encoder.classes_)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train, X_test, X_train_scaled, X_test_scaled, y_train, y_test, class_names


def build_mlp_model(input_dim: int) -> tf.keras.Model:
    """Tworzy prostą wielowarstwową sieć neuronową (MLP) do klasyfikacji binarnej.

    Args:
        input_dim: Liczba cech wejściowych.

    Returns:
        Skompilowany model Keras.
    """
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(input_dim,)),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(16, activation="relu"),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def save_comparison_plot(
    accuracies: dict[str, float],
    history: tf.keras.callbacks.History,
    output_path: Path,
) -> None:
    """Zapisuje wykres porównania skuteczności modeli oraz krzywą uczenia MLP.

    Args:
        accuracies: Słownik {nazwa_modelu: test_accuracy}.
        history: Obiekt historii treningu sieci neuronowej.
        output_path: Ścieżka docelowa pliku PNG.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # Wykres 1: Porównanie accuracy na zbiorze testowym
    names = list(accuracies.keys())
    values = [v * 100 for v in accuracies.values()]
    bars = axes[0].bar(names, values, color=["#4C72B0", "#55A868", "#C44E52"])
    axes[0].set_title("Porównanie dokładności na zbiorze testowym (Rice)")
    axes[0].set_ylabel("Accuracy [%]")
    axes[0].set_ylim(0, 105)
    axes[0].grid(axis="y", linestyle="--", alpha=0.5)
    for bar, val in zip(bars, values):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            val + 1.2,
            f"{val:.2f}%",
            ha="center",
            va="bottom",
            fontweight="bold",
        )

    # Wykres 2: Przebieg uczenia sieci MLP
    axes[1].plot(history.history["accuracy"], label="Train accuracy")
    axes[1].plot(history.history["val_accuracy"], label="Val accuracy")
    axes[1].set_title("Przebieg uczenia sieci neuronowej (MLP)")
    axes[1].set_xlabel("Epoka")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


def main() -> None:
    """Uruchamia pełny eksperyment dla Zadania 1 i zapisuje wyniki."""
    tf.keras.utils.set_random_seed(SEED)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    log_lines: list[str] = []

    log_message("=== ZADANIE 1: Klasyfikacja zbioru Rice ===", log_lines)
    (
        X_train,
        X_test,
        X_train_scaled,
        X_test_scaled,
        y_train,
        y_test,
        class_names,
    ) = load_and_prepare_data(DATA_PATH)
    log_message(
        f"Liczba próbek: train={len(X_train)}, test={len(X_test)}, klasy={class_names}\n",
        log_lines,
    )

    # 1. Drzewo decyzyjne (nie wymaga skalowania cech)
    dt_model = DecisionTreeClassifier(random_state=SEED)
    dt_model.fit(X_train, y_train)
    dt_preds = dt_model.predict(X_test)
    dt_acc = accuracy_score(y_test, dt_preds)

    log_message(f"--- Decision Tree (Accuracy: {dt_acc:.4f}) ---", log_lines)
    log_message(
        classification_report(y_test, dt_preds, target_names=class_names),
        log_lines,
    )

    # 2. SVM (wymaga skalowania cech)
    svm_model = SVC(kernel="rbf", random_state=SEED)
    svm_model.fit(X_train_scaled, y_train)
    svm_preds = svm_model.predict(X_test_scaled)
    svm_acc = accuracy_score(y_test, svm_preds)

    log_message(f"--- SVM RBF (Accuracy: {svm_acc:.4f}) ---", log_lines)
    log_message(
        classification_report(y_test, svm_preds, target_names=class_names),
        log_lines,
    )

    # 3. Sieć neuronowa MLP (wymaga skalowania cech)
    mlp_model = build_mlp_model(input_dim=X_train_scaled.shape[1])
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=6, restore_best_weights=True
    )
    history = mlp_model.fit(
        X_train_scaled,
        y_train,
        epochs=50,
        batch_size=32,
        validation_split=0.2,
        callbacks=[early_stop],
        verbose=1,
    )

    mlp_probs = mlp_model.predict(X_test_scaled, verbose=0).reshape(-1)
    mlp_preds = (mlp_probs >= 0.5).astype(int)
    mlp_acc = accuracy_score(y_test, mlp_preds)

    log_message(f"--- Sieć neuronowa MLP (Accuracy: {mlp_acc:.4f}) ---", log_lines)
    log_message(
        classification_report(y_test, mlp_preds, target_names=class_names),
        log_lines,
    )

    # Podsumowanie i zapis artefaktów
    accuracies = {
        "Decision Tree": dt_acc,
        "SVM (RBF)": svm_acc,
        "Neural Net (MLP)": mlp_acc,
    }
    log_message("=== PODSUMOWANIE ACCURACY ===", log_lines)
    for name, acc in accuracies.items():
        log_message(f"{name:<18}: {acc * 100:.2f}%", log_lines)

    log_path = RESULTS_DIR / "task1_logs.txt"
    plot_path = RESULTS_DIR / "task1_comparison.png"
    log_path.write_text("\n".join(log_lines), encoding="utf-8")
    save_comparison_plot(accuracies, history, plot_path)

    print(f"\nZapisano logi: {log_path}")
    print(f"Zapisano wykres: {plot_path}")


if __name__ == "__main__":
    main()