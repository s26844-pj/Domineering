"""Zadanie 4: Własny przypadek użycia – analiza sentymentu recenzji filmowych (NLP / IMDB).

Skrypt wykorzystuje sieć neuronową z warstwą Embedding oraz GlobalAveragePooling1D
do binarnej klasyfikacji tekstu (recenzja pozytywna vs negatywna) na zbiorze IMDB.
Po ewaluacji testuje wytrenowany model na własnych przykładowych zdaniach w języku angielskim.

Autorzy: Michał Kujawa, Łukasz Dahm
Instrukcja użycia:
    pip install -r requirements.txt
    python task4_imdb_sentiment.py
Referencje: Large Movie Review Dataset / IMDB (https://ai.stanford.edu/~amaas/data/sentiment/).
"""

from pathlib import Path
import re
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report

SEED = 42
RESULTS_DIR = Path("results")

# Parametry tokenizacji zgodne z keras.datasets.imdb.load_data()
VOCAB_SIZE = 10000
MAX_LEN = 200
INDEX_OFFSET = 3  # Przesunięcie dla tokenów specjalnych w Keras IMDB
PAD_TOKEN = 0
START_TOKEN = 1
OOV_TOKEN = 2


def log_message(message: str, log_lines: list[str]) -> None:
    """Wypisuje komunikat w konsoli i dopisuje go do listy logów.

    Args:
        message: Treść komunikatu.
        log_lines: Lista przechowująca linie logu.
    """
    print(message)
    log_lines.append(message)


def load_and_prepare_imdb():
    """Wczytuje zbiór IMDB i wyrównuje długość sekwencji (padding).

    Returns:
        Krotka (X_train, y_train, X_test, y_test) gotowa do podania do sieci.
    """
    (X_train, y_train), (X_test, y_test) = tf.keras.datasets.imdb.load_data(
        num_words=VOCAB_SIZE,
        start_char=START_TOKEN,
        oov_char=OOV_TOKEN,
        index_from=INDEX_OFFSET,
    )

    X_train = tf.keras.utils.pad_sequences(
        X_train, maxlen=MAX_LEN, padding="post", truncating="post", value=PAD_TOKEN
    )
    X_test = tf.keras.utils.pad_sequences(
        X_test, maxlen=MAX_LEN, padding="post", truncating="post", value=PAD_TOKEN
    )
    return X_train, y_train, X_test, y_test


def build_sentiment_model(vocab_size: int, max_len: int) -> tf.keras.Model:
    """Tworzy lekką sieć neuronową do klasyfikacji sentymentu tekstu.

    Args:
        vocab_size: Rozmiar słownika (liczba najczęstszych słów).
        max_len: Maksymalna długość wejściowej sekwencji tokenów.

    Returns:
        Skompilowany model Keras.
    """
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(max_len,)),
            tf.keras.layers.Embedding(input_dim=vocab_size, output_dim=32),
            tf.keras.layers.GlobalAveragePooling1D(),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def encode_custom_review(
    text: str,
    word_index: dict[str, int],
    vocab_size: int = VOCAB_SIZE,
    max_len: int = MAX_LEN,
) -> np.ndarray:
    """Koduje własną recenzję tekstową na wektor tokenów zgodny ze słownikiem IMDB.

    Oczyszcza tekst z wielkich liter i interpunkcji, dodaje token startowy,
    uwzględnia przesunięcie indeksów (+3) oraz mapuje nieznane lub zbyt rzadkie
    słowa na token OOV (2).

    Args:
        text: Surowy tekst recenzji w języku angielskim.
        word_index: Słownik {słowo: surowy_indeks} z keras.datasets.imdb.get_word_index().
        vocab_size: Maksymalny rozmiar słownika użyty podczas treningu.
        max_len: Docelowa długość sekwencji po paddingu.

    Returns:
        Tablica NumPy o kształcie (1, max_len).
    """
    # Zamiana na małe litery i usunięcie znaków interpunkcyjnych (z zachowaniem apostrofów w słowach)
    cleaned = re.sub(r"[^a-z0-9'\s]", " ", text.lower())
    words = [w.strip("'") for w in cleaned.split() if w.strip("'")]

    encoded = [START_TOKEN]
    for word in words:
        raw_idx = word_index.get(word)
        if raw_idx is not None:
            shifted_idx = raw_idx + INDEX_OFFSET
            if shifted_idx < vocab_size:
                encoded.append(shifted_idx)
            else:
                encoded.append(OOV_TOKEN)
        else:
            encoded.append(OOV_TOKEN)

    return tf.keras.utils.pad_sequences(
        [encoded], maxlen=max_len, padding="post", truncating="post", value=PAD_TOKEN
    )


def save_history_plot(history: tf.keras.callbacks.History, output_path: Path) -> None:
    """Zapisuje wykres dokładności i straty podczas treningu modelu NLP.

    Args:
        history: Historia treningu z metody model.fit().
        output_path: Ścieżka docelowa pliku PNG.
    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].plot(history.history["accuracy"], label="Train")
    axes[0].plot(history.history["val_accuracy"], label="Validation")
    axes[0].set_title("Accuracy (IMDB Sentiment)")
    axes[0].set_xlabel("Epoka")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(linestyle="--", alpha=0.5)

    axes[1].plot(history.history["loss"], label="Train")
    axes[1].plot(history.history["val_loss"], label="Validation")
    axes[1].set_title("Loss (IMDB Sentiment)")
    axes[1].set_xlabel("Epoka")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


def main() -> None:
    """Trenuje model sentymentu IMDB, ewaluuje go i sprawdza na własnych zdaniach."""
    tf.keras.utils.set_random_seed(SEED)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    log_lines: list[str] = []

    log_message("=== ZADANIE 4: Analiza sentymentu recenzji filmowych (IMDB) ===", log_lines)
    X_train, y_train, X_test, y_test = load_and_prepare_imdb()
    log_message(
        f"Zbiór: train={X_train.shape}, test={X_test.shape}, vocab_size={VOCAB_SIZE}, max_len={MAX_LEN}\n",
        log_lines,
    )

    model = build_sentiment_model(vocab_size=VOCAB_SIZE, max_len=MAX_LEN)
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=3, restore_best_weights=True
    )

    history = model.fit(
        X_train,
        y_train,
        epochs=15,
        batch_size=64,
        validation_split=0.2,
        callbacks=[early_stop],
        verbose=1,
    )

    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    y_probs = model.predict(X_test, verbose=0).reshape(-1)
    y_pred = (y_probs >= 0.5).astype(int)

    log_message(f"Test loss     : {test_loss:.4f}", log_lines)
    log_message(f"Test accuracy : {test_acc * 100:.2f}%\n", log_lines)
    log_message("=== RAPORT KLASYFIKACJI ===", log_lines)
    log_message(
        classification_report(y_test, y_pred, target_names=["Negatywna", "Pozytywna"]),
        log_lines,
    )

    # Predykcja na własnych przykładowych recenzjach
    word_index = tf.keras.datasets.imdb.get_word_index()
    sample_reviews = [
        "This movie was absolutely fantastic! Great acting, brilliant story and amazing ending.",
        "Terrible waste of time. Boring plot, bad dialogue and awful characters.",
        "I really enjoyed watching this film, the soundtrack and visuals were wonderful!",
        "Not worth watching at all, painfully slow and completely predictable.",
    ]

    log_message("=== TEST NA WŁASNYCH RECENZJACH ===", log_lines)
    for review in sample_reviews:
        encoded = encode_custom_review(review, word_index)
        prob = float(model.predict(encoded, verbose=0)[0][0])
        sentiment = "Pozytywna" if prob >= 0.5 else "Negatywna"
        log_message(f"Recenzja : {review}", log_lines)
        log_message(f"Wynik    : {sentiment} (prawdopodobieństwo pozytywnej: {prob:.4f})\n", log_lines)

    log_path = RESULTS_DIR / "task4_logs.txt"
    plot_path = RESULTS_DIR / "task4_history.png"
    log_path.write_text("\n".join(log_lines), encoding="utf-8")
    save_history_plot(history, plot_path)

    print(f"\nZapisano logi: {log_path}")
    print(f"Zapisano wykres: {plot_path}")


if __name__ == "__main__":
    main()