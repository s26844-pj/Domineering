"""Zadanie 3: Klasyfikacja ubrań (Fashion-MNIST) wraz z macierzą pomyłek.

Skrypt wczytuje wbudowany zbiór Fashion-MNIST (10 klas ubrań, 28x28 px),
trenuje sieć konwolucyjną (CNN), zapisuje wykres przebiegu uczenia, szczegółowy
raport klasyfikacji oraz macierz pomyłek (Confusion Matrix) w folderze results/.

Autorzy: Michał Kujawa, Łukasz Dahm
Instrukcja użycia:
    pip install -r requirements.txt
    python task3_fashion_mnist.py
Referencje: Zbiór Fashion-MNIST (tf.keras.datasets.fashion_mnist).
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

SEED = 42
RESULTS_DIR = Path("results")

CLASS_NAMES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]


def log_message(message: str, log_lines: list[str]) -> None:
    """Wypisuje komunikat w konsoli i zapisuje go do listy logów.

    Args:
        message: Treść komunikatu.
        log_lines: Lista linii do zapisu w pliku.
    """
    print(message)
    log_lines.append(message)


def load_fashion_mnist():
    """Wczytuje i normalizuje zbiór Fashion-MNIST oraz dodaje wymiar kanału.

    Returns:
        Krotka (X_train, y_train, X_test, y_test) o kształcie obrazów (N, 28, 28, 1).
    """
    (X_train, y_train), (X_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()
    X_train = np.expand_dims(X_train.astype("float32") / 255.0, axis=-1)
    X_test = np.expand_dims(X_test.astype("float32") / 255.0, axis=-1)
    return X_train, y_train, X_test, y_test


def build_cnn_model(input_shape: tuple[int, int, int], num_classes: int) -> tf.keras.Model:
    """Tworzy prostą sieć konwolucyjną do klasyfikacji Fashion-MNIST.

    Args:
        input_shape: Kształt obrazu wejściowego (28, 28, 1).
        num_classes: Liczba klas (10).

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
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dense(num_classes, activation="softmax"),
        ]
    )
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def save_history_plot(history: tf.keras.callbacks.History, output_path: Path) -> None:
    """Zapisuje wykres dokładności i straty podczas treningu.

    Args:
        history: Historia treningu z metody model.fit().
        output_path: Ścieżka docelowa pliku PNG.
    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].plot(history.history["accuracy"], label="Train")
    axes[0].plot(history.history["val_accuracy"], label="Validation")
    axes[0].set_title("Accuracy (Fashion-MNIST)")
    axes[0].set_xlabel("Epoka")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(linestyle="--", alpha=0.5)

    axes[1].plot(history.history["loss"], label="Train")
    axes[1].plot(history.history["val_loss"], label="Validation")
    axes[1].set_title("Loss (Fashion-MNIST)")
    axes[1].set_xlabel("Epoka")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


def save_confusion_matrix_plot(
    y_true: np.ndarray, y_pred: np.ndarray, output_path: Path
) -> None:
    """Rysuje i zapisuje macierz pomyłek (Confusion Matrix) dla 10 klas ubrań.

    Args:
        y_true: Prawdziwe etykiety testowe.
        y_pred: Przewidziane etykiety testowe.
        output_path: Ścieżka docelowa pliku PNG.
    """
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
    )
    plt.title("Confusion Matrix – Fashion-MNIST")
    plt.xlabel("Przewidziana klasa")
    plt.ylabel("Prawdziwa klasa")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


def main() -> None:
    """Uruchamia trening, ewaluację i zapis wyników dla Zadania 3."""
    tf.keras.utils.set_random_seed(SEED)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    log_lines: list[str] = []

    log_message("=== ZADANIE 3: Klasyfikacja ubrań (Fashion-MNIST) ===", log_lines)
    X_train, y_train, X_test, y_test = load_fashion_mnist()
    log_message(f"Kształt danych: train={X_train.shape}, test={X_test.shape}\n", log_lines)

    model = build_cnn_model(input_shape=X_train.shape[1:], num_classes=len(CLASS_NAMES))
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=3, restore_best_weights=True
    )

    history = model.fit(
        X_train,
        y_train,
        epochs=12,
        batch_size=64,
        validation_split=0.1,
        callbacks=[early_stop],
        verbose=1,
    )

    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)

    log_message(f"Test loss     : {test_loss:.4f}", log_lines)
    log_message(f"Test accuracy : {test_acc * 100:.2f}%\n", log_lines)
    log_message("=== RAPORT KLASYFIKACJI ===", log_lines)
    log_message(classification_report(y_test, y_pred, target_names=CLASS_NAMES), log_lines)

    log_path = RESULTS_DIR / "task3_logs.txt"
    history_path = RESULTS_DIR / "task3_history.png"
    cm_path = RESULTS_DIR / "task3_confusion_matrix.png"

    log_path.write_text("\n".join(log_lines), encoding="utf-8")
    save_history_plot(history, history_path)
    save_confusion_matrix_plot(y_test, y_pred, cm_path)

    print(f"\nZapisano logi: {log_path}")
    print(f"Zapisano wykres uczenia: {history_path}")
    print(f"Zapisano macierz pomyłek: {cm_path}")


if __name__ == "__main__":
    main()