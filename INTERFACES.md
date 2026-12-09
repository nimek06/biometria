# Kontrakt interfejsów projektu

## Etap 0 — wspólne ustalenia zespołu

Kontrakt dotyczy lokalnej symulacji na danych syntetycznych. Podstawą kontraktu są plan prac, opis repozytorium i wspólne ustalenia zespołu.

Dokumenty powiązane:
- [PLAN_PRACY.md](PLAN_PRACY.md)
- [README.md](README.md)

## 1. Struktura repozytorium i odpowiedzialność modułów

Pakiet znajduje się w `src/biometric_sim/`. Plik `config.py` definiuje zamrożoną dataklasę `ExperimentConfig`, którą `__init__.py` udostępnia również z `biometric_sim`.

Plik `pyproject.toml` deklaruje zależności i ustawienia pytest. Lokalne dane trafiają do `data/generated/`, a wyniki i wykresy do `reports/`. Git pomija zawartość tych katalogów z wyjątkiem plików `.gitkeep`.

| Plik | Odpowiedzialność |
| --- | --- |
| `config.py` | Wspólna konfiguracja eksperymentów |
| `data.py` | Generowanie i przygotowanie danych syntetycznych |
| `oracle.py` | Syntetyczna wyrocznia biometryczna |
| `attacks.py` | Algorytmy rekonstrukcji i metody porównawcze |
| `metrics.py` | Obliczanie metryk |
| `experiments.py` | Przeprowadzanie eksperymentów i zapis wyników |
| `visualization.py` | Geometria 2D i wykresy wynikowe |
| `app.py` | Opcjonalny panel Streamlit |
| `tests/` | Testy jednostkowe i integracyjne |

## 2. Wektory, odległość i normalizacja

Przyjmujemy następujący format danych:

- Typ tablic: `numpy.ndarray`.
- Typ danych: `np.float64`.
- Kształt pojedynczego wektora: `(d,)`.
- Kształt populacji: `(n, d)`.
- `d` oznacza wymiar przestrzeni.
- `n` oznacza liczbę próbek.

Nazewnictwo wektorów i zbiorów:

| Nazwa | Znaczenie |
| --- | --- |
| `template` | Syntetyczny szablon referencyjny |
| `q` | Wektor zapytania |
| `estimate` | Estymowany wektor |
| `background` | Syntetyczny zbiór tła |
| `genuine` | Próbki autentyczne |
| `impostors` | Próbki impostorów |

Współrzędne wektorów muszą być skończone.

Błędny typ tablicy lub `dtype` powoduje `TypeError`. Niepoprawny kształt, niezgodny wymiar lub wartości `NaN` i `inf` powodują `ValueError`.

Moduły nie modyfikują przekazanych tablic wejściowych.

### Miara odległości

W wersji bazowej wykorzystujemy odległość euklidesową L2:

$$
L_2(x,y) = \|x-y\|_2
$$

Parametr `threshold` oznacza promień obszaru akceptacji w jednostkach odległości L2.

Warunek akceptacji bez szumu:

$$
\|f-q\|_2 \leq T
$$

Brzeg obszaru należy do obszaru akceptacji.

### Normalizacja

Za normalizację danych populacyjnych odpowiada `data.py`.

W scenariuszach populacyjnych szablon oraz każdy wektor populacji mają normę L2 równą 1.

Wektor o normie zerowej podczas normalizacji powoduje `ValueError`.

Scenariusz geometrii 2D korzysta z zadanych współrzędnych bez obowiązkowej normalizacji.

Wyrocznia, metryki i wizualizacja nie normalizują samodzielnie otrzymanych danych.

## 3. Wspólna konfiguracja

Konfiguracja eksperymentów jest przechowywana w klasie `ExperimentConfig`.

| Parametr | Typ | Dopuszczalne wartości | Wartość domyślna |
| --- | --- | --- | --- |
| `dimension` | `int` | >= 2 | 512 |
| `threshold` | `float` | > 0, wartość skończona | 0.5 |
| `noise_sigma` | `float` | >= 0, wartość skończona | 0.0 |
| `random_seed` | `int` | >= 0 | 42 |
| `bisection_steps` | `int` | >= 1 | 20 |

Zachowujemy istniejące nazwy parametrów konfiguracji.

Pole `bisection_steps` zostanie dodane na końcu dataklasy w celu zachowania kompatybilności z dotychczasowymi wywołaniami konstruktora.

Konfiguracja będzie zawierała walidację poprawności wszystkich parametrów.

Wartości domyślne stanowią punkt odniesienia dla pierwszych uruchomień. Nie są to wartości ustalone na stałe dla wszystkich eksperymentów.

W wersji bazowej wykorzystujemy wyłącznie odległość L2. Pozostałe miary mogą zostać dodane w późniejszych etapach projektu.

Dodatkowe parametry scenariuszy:

- `background_size`
- `genuine_size`
- `impostor_size`
- `trial_count`
- `noise_sigmas`
- `target_fmr`

Ich wartości zostaną ustalone podczas przygotowania eksperymentów.

Każda seria eksperymentalna zawiera co najmniej jedno powtórzenie oraz niepustą listę poziomów szumu.

## 4. Publiczny interfejs syntetycznej wyroczni

Ścieżka importu:

```python
from biometric_sim.oracle import BiometricOracle
```

| Element | Kontrakt |
| --- | --- |
| `BiometricOracle(template, config, *, rng)` | Przyjmuje syntetyczny szablon, konfigurację i generator pseudolosowy |
| `verify(q: np.ndarray) -> bool` | Zwraca decyzję o akceptacji lub odrzuceniu zapytania |
| `query_count: int` | Publiczny licznik poprawnych zapytań, dostępny tylko do odczytu |

Instancja wyroczni przechowuje prywatną kopię syntetycznego szablonu.

### Weryfikacja bez szumu

Dla `noise_sigma == 0` decyzja jest deterministyczna:

$$
\|f-q\|_2 \leq T
$$

Generator pseudolosowy nie jest w tym przypadku wykorzystywany.

### Weryfikacja z szumem

Dla `noise_sigma > 0` każde poprawne wywołanie wykorzystuje niezależną próbkę szumu:

$$
\varepsilon \sim \mathcal{N}(0,\sigma^2)
$$

Warunek akceptacji:

$$
\|f-q\|_2 \leq T+\varepsilon
$$

Efektywny próg może przyjmować wartości ujemne.

### Zliczanie zapytań

- Nowa instancja wyroczni rozpoczyna działanie z licznikiem równym 0.
- Każde poprawne wywołanie `verify()` zwiększa licznik o 1.
- Licznik jest zwiększany niezależnie od wyniku weryfikacji.
- Walidacja danych wejściowych następuje przed zliczeniem zapytania i losowaniem szumu.
- Niepoprawne zapytania nie zwiększają licznika.

Publiczna metoda weryfikacji zwraca wyłącznie wartość typu `bool`. Obliczona odległość, prywatny szablon i efektywny próg pozostają wewnątrz instancji.

## 5. Metryki i dane do oceny

Moduł `metrics.py` otrzymuje decyzje dla prób `genuine` i `impostors` jako osobne tablice `numpy.ndarray` o typie `np.bool_` i kształcie `(n,)`.

Wartość `True` oznacza akceptację, a `False` odrzucenie.

Moduł zwraca słownik zawierający obliczone metryki i liczniki.

| Nazwa | Znaczenie |
| --- | --- |
| `frr` | Współczynnik fałszywych odrzuceń |
| `fmr` | Współczynnik fałszywych dopasowań |
| `reconstruction_error_l2` | Odległość L2 między szablonem a estymatą |
| `within_threshold` | Informacja, czy estymata znajduje się w bazowym obszarze akceptacji |
| `within_threshold_rate` | Odsetek estymat znajdujących się w bazowym obszarze akceptacji |
| `query_count` | Liczba poprawnych zapytań do wyroczni |

### FRR

$$
FRR = \frac{false\_reject\_count}{genuine\_count}
$$

### FMR

$$
FMR = \frac{false\_match\_count}{impostor\_count}
$$

### Błąd rekonstrukcji

$$
E = \|f-\hat{f}\|_2
$$

### Ocena względem bazowego progu

$$
E \leq T
$$

Metryki FRR, FMR i `within_threshold_rate` przyjmują wartości od 0 do 1.

Przy zerowym mianowniku metryka przyjmuje wartość `None`.

Agregaty FRR i FMR obliczamy na podstawie sum odpowiednich liczników i mianowników.

W eksperymentach dotyczących obrony porównujemy poziomy szumu przy tym samym progu bazowym.

Jeżeli próg jest kalibrowany, wykorzystujemy odrębny zbiór syntetycznych impostorów i `noise_sigma = 0`.

Docelowa wartość FMR i metoda kalibracji zostaną ustalone podczas przygotowania eksperymentów.

## 6. Losowość i odtwarzalność

Generatory pseudolosowe tworzymy za pomocą:

```python
numpy.random.default_rng()
```

Moduły wykorzystujące losowość przyjmują generator typu:

```python
numpy.random.Generator
```

Nie korzystamy z globalnego stanu generatora NumPy.

Parametr `random_seed` stanowi wspólne ziarno, z którego za pomocą `numpy.random.SeedSequence` wyprowadzamy niezależne strumienie.

| Zastosowanie | Wejście SeedSequence |
| --- | --- |
| Generowanie danych | `[random_seed, 0, trial_index]` |
| Decyzje wyroczni | `[random_seed, 1, trial_index, noise_index]` |
| Kalibracja progu | `[random_seed, 2]` |

Indeksy rozpoczynają się od zera.

W obrębie jednego powtórzenia wykorzystujemy te same dane dla wszystkich poziomów szumu.

Dla każdego pomiaru decyzji tworzymy nową instancję wyroczni.

Próby autentyczne oceniamy przed próbami impostorów, zachowując kolejność wierszy w obu zbiorach.

Odtwarzalność eksperymentów opiera się na zapisanych parametrach, ziarnach generatorów, kolejności próbek oraz wersjach bibliotek.

## 7. Format zapisu wyników

Wyniki pojedynczej serii eksperymentalnej zapisujemy w katalogu:

```text
reports/<run_id>/
├── config.json
└── results.csv
```

### results.csv

Plik CSV wykorzystuje:

- Kodowanie UTF-8.
- Przecinek jako separator.
- Kropkę jako separator dziesiętny.
- Nagłówek zawierający nazwy kolumn.

Każdy wiersz opisuje pojedynczy pomiar dla określonego powtórzenia, poziomu szumu i metody.

Identyfikator pomiaru:

```text
(trial_index, noise_index, method)
```

Przyjmujemy następujący nagłówek:

```csv
trial_index,noise_index,method,dimension,threshold,noise_sigma,query_count,reconstruction_error_l2,within_threshold,genuine_count,false_reject_count,frr,impostor_count,false_match_count,fmr
```

Każdy wiersz jest dostępny w pamięci jako słownik z kluczami odpowiadającymi nazwom kolumn.

Wiersze dotyczące samej weryfikacji wykorzystują `method=verification`.

Wartości `threshold` i `noise_sigma` odpowiadają rzeczywistym parametrom wykorzystanym w danym pomiarze.

W CSV wartości logiczne `within_threshold` zapisujemy jako `1` lub `0`, a niedostępne metryki jako puste pola.

### config.json

Plik JSON zawiera:

- Nazwę scenariusza (`scenario`).
- Wszystkie pola `ExperimentConfig` w obiekcie `config`.
- Listę poziomów szumu (`noise_sigmas`).
- Liczbę powtórzeń (`trial_count`).
- Dodatkowe parametry scenariusza (`scenario_params`).
- Wersje wykorzystanych bibliotek (`versions`).

Brak wartości w JSON zapisujemy jako `null`.

Zapisane parametry muszą umożliwiać odtworzenie eksperymentu.

Wizualizacje korzystają z tych samych nazw pól, a agregaty obliczają na podstawie wierszy poszczególnych prób.

## 8. Zależności między modułami

- `config.py` przechowuje wspólną konfigurację.
- `data.py` generuje dane syntetyczne.
- `oracle.py` realizuje weryfikację.
- `attacks.py` zawiera algorytmy rekonstrukcji i metody porównawcze.
- `metrics.py` oblicza metryki na podstawie dostępnych danych.
- `experiments.py` koordynuje przebieg eksperymentów.
- `visualization.py` odpowiada za prezentację wyników.
- `app.py` korzysta z warstwy eksperymentów i wizualizacji.

Moduły wizualizacji wykorzystują Matplotlib i zwracają obiekty typu:

```python
matplotlib.figure.Figure
```

Streamlit pozostaje opcjonalną zależnością dostępną poprzez dodatek `ui`.

## 9. Testy i integracja

Do testowania wykorzystujemy pytest dostępny poprzez dodatek `dev`.

Testy obejmują:

- Walidację parametrów konfiguracji.
- Walidację typów i wymiarów wektorów.
- Poprawność decyzji wyroczni.
- Zachowanie na granicy progu.
- Poprawność licznika zapytań.
- Odtwarzalność działania generatorów pseudolosowych.
- Poprawność normalizacji danych.
- Poprawność metryk FRR i FMR.
- Obsługę pustych zbiorów.
- Zapis i odczyt wyników eksperymentów.
- Generowanie wykresów.

Test integracyjny powinien obejmować przeprowadzenie małej serii eksperymentalnej na danych syntetycznych, zapis wyników, odtworzenie konfiguracji oraz wygenerowanie wykresu.

Scenariusze 2D i 512D korzystają z tego samego kontraktu wektorów.

Zmiany integrujemy poprzez pull request z przeglądem przez co najmniej jednego innego członka zespołu.

## 10. Ustalenia zespołu i dalsze eksperymenty

Na potrzeby wersji bazowej przyjmujemy:

- Odległość euklidesową L2.
- Domknięty obszar akceptacji.
- Domyślny wymiar przestrzeni równy 512.
- Domyślny próg równy 0.5.
- Domyślną liczbę kroków bisekcji równą 20.
- Brak szumu w konfiguracji bazowej.
- Seed równy 42.
- Typ danych `float64`.
- Wspólny interfejs wyroczni.
- Niezależne strumienie losowości.
- Wspólne definicje metryk.
- Zapis wyników w formatach CSV i JSON.

W pierwszej kolejności implementujemy i weryfikujemy wersję bazową projektu.

W kolejnych etapach przeprowadzimy eksperymenty badające wpływ parametrów na uzyskiwane wyniki.

Liczebności populacji, parametry generatora danych, docelowy FMR, metoda kalibracji progu, zakres poziomów szumu oraz liczba powtórzeń zostaną ustalone podczas przygotowania eksperymentów.

Wszystkie eksperymenty wykorzystują wyłącznie lokalne dane syntetyczne.

Podział obowiązków pozostaje zgodny z [PLAN_PRACY.md](PLAN_PRACY.md).