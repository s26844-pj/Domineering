## Autorzy

- **Michał Kujawa**
- **Łukasz Dahm**

# Sieci Neuronowe dla Klasyfikacji – Narzędzia Sztucznej Inteligencji

Projekt realizujący ćwiczenia z klasyfikacji przy użyciu sieci neuronowych w **Python + TensorFlow (Keras)**.

## Struktura projektu

- `rice.csv` – zbiór danych Rice (Cammeo i Osmancik) do Zadania 1.
- `task1_rice.py` – **Zadanie 1**: porównanie sieci neuronowej (MLP) z Drzewem decyzyjnym i SVM (ze skalowaniem cech dla SVM i MLP).
- `task2_cifar10_animals.py` – **Zadanie 2**: klasyfikacja 6 klas zwierząt ze zbioru CIFAR-10 (etykiety przemapowane `2..7 -> 0..5`) oraz **porównanie dwóch rozmiarów sieci CNN** (`Small CNN` vs `Large CNN`).
- `task3_fashion_mnist.py` – **Zadanie 3**: klasyfikacja ubrań ze zbioru Fashion-MNIST wraz z **macierzą pomyłek (Confusion Matrix)**.
- `task4_imdb_sentiment.py` – **Zadanie 4 (własny przypadek użycia)**: analiza sentymentu recenzji filmowych (NLP, zbiór IMDB) z testem na własnych tekstach.
- `requirements.txt` – wymagane biblioteki Pythona.
- `results/` – folder tworzony automatycznie podczas uruchamiania skryptów, zawierający logi (`.txt`) i wykresy (`.png`).

## Uruchomienie w Google Colab (zalecane – GPU)

1. Utwórz nowy notatnik w Google Colab i włącz akcelerację GPU: `Środowisko wykonawcze -> Zmień typ środowiska wykonawczego -> T4 GPU`.
2. Prześlij pliki `.py` oraz `rice.csv` do katalogu roboczego (`/content/`).
3. Uruchom wybrane skrypty w komórkach:
   ```bash
   !python task1_rice.py
   !python task2_cifar10_animals.py
   !python task3_fashion_mnist.py
   !python task4_imdb_sentiment.py
   ```

## Uruchomienie lokalne

```bash
pip install -r requirements.txt
python task1_rice.py
python task2_cifar10_animals.py
python task3_fashion_mnist.py
python task4_imdb_sentiment.py
```

## Wyniki eksperymentów i wnioski

### Zadanie 1 – Zbiór Rice (Cammeo i Osmancik): MLP vs Decision Tree vs SVM

| Model                                | Accuracy (test) | F1-score (macro) |
| ------------------------------------ | --------------- | ---------------- |
| Decision Tree                        | 89.76%          | 0.90             |
| SVM (RBF, ze skalowaniem)            | 91.08%          | 0.91             |
| Sieć neuronowa (MLP, ze skalowaniem) | 90.94%          | 0.91             |

**Wnioski:** Sieć neuronowa (MLP) osiągnęła wynik niemal identyczny jak SVM (różnica 0,14 p.p. na 762 próbkach testowych odpowiada pojedynczej próbce) i wyraźnie przewyższyła pojedyncze drzewo decyzyjne. Potwierdza to, że dla dobrze ustrukturyzowanych danych tabelarycznych klasyczny SVM i prosta sieć gęsta działają porównywalnie dobrze.

![Porównanie modeli na zbiorze Rice](results/task1_comparison.png)

---

### Zadanie 2 – Rozpoznawanie zwierząt (CIFAR-10, 6 klas) – porównanie dwóch rozmiarów sieci

| Architektura | Liczba parametrów | Czas treningu (T4 GPU) | Test loss | Test accuracy |
| ------------ | ----------------- | ---------------------- | --------- | ------------- |
| Small CNN    | 281 990           | 40.4 s                 | 0.8731    | 67.75%        |
| Large CNN    | 403 366           | 93.1 s                 | 0.7022    | 75.78%        |

**Wnioski:** Zwiększenie głębokości sieci i dodanie warstw `BatchNormalization` oraz `Dropout` poprawiło dokładność testową o **+8,03 p.p.** kosztem dłuższego czasu uczenia (~2,3×) i większej liczby parametrów (~43% więcej). Większa sieć wykazała też znacznie mniejsze przeuczenie niż `Small CNN`. Najwyższą skuteczność uzyskano dla klas `horse` (F1 = 0.85) i `frog` (F1 = 0.83), a najniższą dla `cat` (F1 = 0.62).

![Porównanie dwóch rozmiarów sieci na CIFAR-10](results/task2_size_comparison.png)

---

### Zadanie 3 – Rozpoznawanie ubrań (Fashion-MNIST) + Confusion Matrix

- **Test accuracy:** `92.32%` (`Test loss: 0.2434`)
- **Najlepiej rozpoznawane klasy:** `Trouser`, `Sandal`, `Bag` (`F1 = 0.99`) oraz `Sneaker`, `Ankle boot` (`F1 = 0.97`).
- **Najtrudniejsza klasa:** `Shirt` (`F1 = 0.76`, `recall = 0.73`). Na macierzy pomyłek widać, że większość błędów wynika z podobieństwa wizualnego koszul do kategorii `T-shirt/top`, `Pullover` oraz `Coat` w niskiej rozdzielczości 28×28 w skali szarości.

![Przebieg uczenia Fashion-MNIST](results/task3_history.png)
![Macierz pomyłek Fashion-MNIST](results/task3_confusion_matrix.png)

---

### Zadanie 4 – Własny przypadek użycia (NLP – analiza sentymentu recenzji IMDB)

- **Test accuracy:** `85.92%` (`Test loss: 0.3348`, `F1 = 0.86` dla obu klas).
- **Test na własnych recenzjach:** model bezbłędnie sklasyfikował wszystkie 4 zdania testowe (prawdopodobieństwa dla recenzji pozytywnych: `0.9217` i `0.8541`; dla negatywnych: `0.0125` i `0.1744`). Zastosowanie warstwy `Embedding` oraz `GlobalAveragePooling1D` pozwoliło skutecznie rozszerzyć zastosowania sieci neuronowych na dane tekstowe (NLP).

![Przebieg uczenia IMDB](results/task4_history.png)
