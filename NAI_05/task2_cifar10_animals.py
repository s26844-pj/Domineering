"""Zadanie 2: Rozpoznawanie zwierząt (CIFAR-10) i porównanie dwóch rozmiarów sieci.

Skrypt filtruje zbiór CIFAR-10 do 6 klas zwierząt (indeksy 2..7), przemapowuje
ich etykiety na zakres 0..5, a następnie trenuje i porównuje dwa modele CNN:
- Small CNN (mniejsza liczba warstw, filtrów i parametrów),
- Large CNN (głębsza architektura z BatchNormalization i większą liczbą filtrów).

Logi i wykresy porównawcze zapisywane są w folderze results/.

Autorzy: Michał Kujawa, Łukasz Dahm
Instrukcja użycia:
    pip install -r requirements.txt
    python task2_cifar10_animals.py
Referencje: Zbiór CIFAR-10 (tf.keras.datasets.cifar10).
"""

from pathlib import Path
import time
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report

SEED = 42
RESULTS_DIR = Path("results")

# Oryginalne indeksy klas zwierząt w CIFAR-10: 2..7
ANIMAL_ORIGINAL_INDICES = [2, 3, 4, 5, 6, 7]
ANIMAL_CLASS_NAMES = ["bird", "cat", "deer", "dog", "frog", "horse"]
LABEL_MAP = {orig: new for new, orig in enumerate(ANIMAL_ORIGINAL_INDICES)}


def log_message(message: str, log_lines: list[str]) -> None:
    """Wypisuje komunikat w konsoli i dopisuje go do listy logów.

    Args:
        message: Treść komunikatu.
        log_lines: Lista przechowująca linie logu.
    """
    print(message)
    log_lines.append(message)


def load_cifar10_animals():
    """Wczytuje CIFAR-10, wybiera 6 klas zwierząt i przemapowuje etykiety 2..7 -> 0..5.

    Returns:
        Krotka (X_train, y_train, X_test, y_test) z obrazami znormalizowanymi do [0, 1]
        oraz etykietami w zakresie 0..5.
    """
    (X_train, y_train), (X_test, y_test) = tf.keras.datasets.cifar10.load_data()
    y_train = y_train.reshape(-1)
    y_test = y_test.reshape(-1)

    train_mask = np.isin(y_train, ANIMAL_ORIGINAL_INDICES)
    test_mask = np.isin(y_test, ANIMAL_ORIGINAL_INDICES)

    X_train = X_train[train_mask].astype("float32") / 255.0
    X_test = X_test[test_mask].astype("float32") / 255.0

    # Przemapowanie etykiet z zakresu 2..7 na 0..5
    y_train = np.array([LABEL_MAP[label] for label in y_train[train_mask]], dtype=np.int32)
    y_test = np.array([LABEL_MAP[label] for label in y_test[test_mask]], dtype=np.int32)

    return X_train, y_train, X_test, y_test


def build_small_cnn(input_shape: tuple[int, int, int], num_classes: int) -> tf.keras.Model:
    """Buduje mniejszą sieć konwolucyjną (Small CNN).

    Args:
        input_shape: Kształt pojedynczego obrazu wejściowego.
        num_classes: Liczba klas wyjściowych.

    Returns:
        Skompilowany model Keras.
    """
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=input_shape),
            tf.keras.layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dense(num_classes, activation="softmax"),
        ],
        name="Small_CNN",
    )
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_large_cnn(input_shape: tuple[int, int, int], num_classes: int) -> tf.keras.Model:
    """Buduje większą sieć konwolucyjną (Large CNN) z BatchNormalization.

    Args:
        input_shape: Kształt pojedynczego obrazu wejściowego.
        num_classes: Liczba klas wyjściowych.

    Returns:
        Skompilowany model Keras.
    """
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=input_shape),
            tf.keras.layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Dropout(0.25),
            tf.keras.layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Dropout(0.25),
            tf.keras.layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dropout(0.4),
            tf.keras.layers.Dense(num_classes, activation="softmax"),
        ],
        name="Large_CNN",
    )
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_and_evaluate(
    model: tf.keras.Model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    epochs: int = 15,
):
    """Trenuje i ewaluuje pojedynczy model CNN.

    Args:
        model: Skompilowany model Keras.
        X_train: Obrazy treningowe.
        y_train: Etykiety treningowe (0..5).
        X_test: Obrazy testowe.
        y_test: Etykiety testowe (0..5).
        epochs: Maksymalna liczba epok treningu.

    Returns:
        Słownik z historią, wynikami na zbiorze testowym, czasem treningu i raportem.
    """
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=4, restore_best_weights=True
    )

    start_time = time.perf_counter()
    history = model.fit(
        X_train,
        y_train,
        epochs=epochs,
        batch_size=64,
        validation_split=0.15,
        callbacks=[early_stop],
        verbose=1,
    )
    elapsed = time.perf_counter() - start_time

    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
    report = classification_report(y_test, y_pred, target_names=ANIMAL_CLASS_NAMES)

    return {
        "name": model.name,
        "params": model.count_params(),
        "train_time": elapsed,
        "test_loss": test_loss,
        "test_acc": test_acc,
        "history": history,
        "report": report,
    }


def save_comparison_plot(small_res: dict, large_res: dict, output_path: Path) -> None:
    """Zapisuje wykres porównujący przebieg uczenia i wynik testowy obu sieci.

    Args:
        small_res: Słownik z wynikami Small CNN.
        large_res: Słownik z wynikami Large CNN.
        output_path: Ścieżka docelowa pliku PNG.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # Krzywe dokładności walidacyjnej
    axes[0].plot(small_res["history"].history["val_accuracy"], label="Small CNN (val)")
    axes[0].plot(large_res["history"].history["val_accuracy"], label="Large CNN (val)")
    axes[0].plot(
        small_res["history"].history["accuracy"], linestyle="--", alpha=0.6, label="Small CNN (train)"
    )
    axes[0].plot(
        large_res["history"].history["accuracy"], linestyle="--", alpha=0.6, label="Large CNN (train)"
    )
    axes[0].set_title("Przebieg uczenia: Small CNN vs Large CNN")
    axes[0].set_xlabel("Epoka")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(linestyle="--", alpha=0.5)

    # Porównanie dokładności testowej
    names = [
        f"Small CNN\n({small_res['params']:,} param.)",
        f"Large CNN\n({large_res['params']:,} param.)",
    ]
    scores = [small_res["test_acc"] * 100, large_res["test_acc"] * 100]
    bars = axes[1].bar(names, scores, color=["#4C72B0", "#55A868"])
    axes[1].set_title("Dokładność testowa (CIFAR-10: 6 klas zwierząt)")
    axes[1].set_ylabel("Accuracy [%]")
    axes[1].set_ylim(0, 105)
    axes[1].grid(axis="y", linestyle="--", alpha=0.5)
    for bar, score in zip(bars, scores):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            score + 1.2,
            f"{score:.2f}%",
            ha="center",
            va="bottom",
            fontweight="bold",
        )

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


def main() -> None:
    """Uruchamia eksperyment porównawczy dwóch rozmiarów sieci dla Zadania 2."""
    tf.keras.utils.set_random_seed(SEED)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    log_lines: list[str] = []

    log_message("=== ZADANIE 2: Rozpoznawanie zwierząt (CIFAR-10) ===", log_lines)
    X_train, y_train, X_test, y_test = load_cifar10_animals()
    log_message(f"Mapowanie etykiet (CIFAR-10 -> lokalne): {LABEL_MAP}", log_lines)
    log_message(f"Klasy (0..5): {ANIMAL_CLASS_NAMES}", log_lines)
    log_message(
        f"Zbiór: train={X_train.shape}, test={X_test.shape}, unikalne etykiety={np.unique(y_train).tolist()}\n",
        log_lines,
    )

    input_shape = X_train.shape[1:]
    num_classes = len(ANIMAL_CLASS_NAMES)

    # Trening mniejszej sieci
    log_message(">>> Trening Small CNN...", log_lines)
    small_model = build_small_cnn(input_shape, num_classes)
    small_res = train_and_evaluate(small_model, X_train, y_train, X_test, y_test, epochs=15)

    # Trening większej sieci
    log_message("\n>>> Trening Large CNN...", log_lines)
    large_model = build_large_cnn(input_shape, num_classes)
    large_res = train_and_evaluate(large_model, X_train, y_train, X_test, y_test, epochs=15)

    # Logowanie wyników obu architektur
    for res in (small_res, large_res):
        log_message(f"\n--- {res['name']} ---", log_lines)
        log_message(f"Liczba parametrów : {res['params']:,}", log_lines)
        log_message(f"Czas treningu     : {res['train_time']:.1f} s", log_lines)
        log_message(f"Test loss         : {res['test_loss']:.4f}", log_lines)
        log_message(f"Test accuracy     : {res['test_acc'] * 100:.2f}%", log_lines)
        log_message(res["report"], log_lines)

    log_path = RESULTS_DIR / "task2_logs.txt"
    plot_path = RESULTS_DIR / "task2_size_comparison.png"
    log_path.write_text("\n".join(log_lines), encoding="utf-8")
    save_comparison_plot(small_res, large_res, plot_path)

    print(f"\nZapisano logi: {log_path}")
    print(f"Zapisano wykres: {plot_path}")


if __name__ == "__main__":
    main()