# Symulator szumu decyzyjnego w biometrii

Projekt zespołowy na kierunku Informatyka Algorytmiczna na Politechnice
Wrocławskiej. Symulator służy do badania modelu weryfikacji progowej i szumu
decyzyjnego. Całość działa lokalnie i wykorzystuje wyłącznie syntetyczne
wektory NumPy.

## Stan realizacji

| Etap | Status | Co jest gotowe |
| --- | --- | --- |
| 0 · Kontrakt techniczny | Zakończony | Format wektorów `float64`, interfejs wyroczni, zasady odtwarzalności i format raportów. [INTERFACES.md](INTERFACES.md) |
| 1 · Konfiguracja i wyrocznia | Zakończony | Walidowana konfiguracja `ExperimentConfig` oraz `BiometricOracle` z decyzją `bool`, licznikiem poprawnych zapytań i opcjonalnym szumem. |
| 2 · Geometria bazowa | Częściowo zrealizowany | Bisekcja jawnego wielomianu, punkty na hipersferze o znanym środku, rozwiązywanie jawnego układu liniowego i wyznaczanie przedziału przecięcia odcinka z hipersferą. |

Wyrocznia przechowuje kopię syntetycznego szablonu i akceptuje zapytanie,
gdy odległość L2 jest mniejsza lub równa progowi. Dla dodatniego
`noise_sigma` dodaje do progu osobną próbkę szumu gaussowskiego przy każdym
poprawnym zapytaniu. Losuje ją z przekazanego generatora NumPy. Funkcja
`bisect_sphere_segment` przyjmuje jawny środek i działa dla `noise_sigma=0`.
Obsługuje odcinek o końcach po przeciwnych stronach sfery lub z końcem na
brzegu.

`attacks.py` zawiera szkielet modułu strategii porównawczych. Moduły
generowania populacji, metryk, eksperymentów i wykresów oraz panel Streamlit
są na etapie szkieletów. Plan obejmuje pomiary FRR/FMR przy różnych poziomach
szumu oraz zapis wyników do CSV i JSON. [PLAN_PRACY.md](PLAN_PRACY.md)

## Konfiguracja

| Parametr | Domyślnie | Znaczenie |
| --- | --- | --- |
| `dimension` | `512` | Liczba współrzędnych wektora. |
| `threshold` | `0.5` | Promień obszaru akceptacji w jednostkach L2. |
| `noise_sigma` | `0.0` | Odchylenie standardowe szumu dodawanego do progu. |
| `random_seed` | `42` | Ziarno, z którego kod wywołujący tworzy generator. |
| `bisection_steps` | `20` | Maksymalna liczba kroków bisekcji. |

## Struktura

```text
.
├── data/
│   └── generated/         # miejsce na lokalne dane syntetyczne
├── reports/               # miejsce na lokalne wykresy i wyniki
├── src/
│   └── biometric_sim/
│       ├── attacks.py     # szkielet strategii porównawczych
│       ├── config.py      # konfiguracja eksperymentów
│       ├── data.py        # szkielet generatora populacji
│       ├── experiments.py # szkielet uruchamiania serii eksperymentów
│       ├── geometry.py    # model hipersfery o jawnym środku
│       ├── metrics.py     # szkielet obliczania metryk
│       ├── numerics.py    # bisekcja, punkty na hipersferze i układy liniowe
│       ├── oracle.py      # symulowana wyrocznia progowa
│       └── visualization.py # szkielet wizualizacji
├── tests/
├── app.py                 # szkielet opcjonalnego panelu Streamlit
└── pyproject.toml
```

Git pomija wygenerowaną zawartość `data/generated/` i `reports/`.

## Instalacja i testy

Wymagany jest Python 3.10 lub nowszy. Polecenia uruchom w katalogu głównym
repozytorium.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m pytest
```

Testy obejmują konfigurację, decyzje wyroczni z szumem i bez szumu, zachowanie
generatora, walidację danych oraz obliczenia numeryczne i geometrię w 2D
i 512D. Dodatek `ui` instaluje opcjonalny Streamlit.

## Przykład w 2D

```python
import numpy as np

from biometric_sim.config import ExperimentConfig
from biometric_sim.geometry import bisect_sphere_segment
from biometric_sim.oracle import BiometricOracle

config = ExperimentConfig(dimension=2)
center = np.zeros(2, dtype=np.float64)
q = np.array([0.5, 0.0], dtype=np.float64)
rng = np.random.default_rng(config.random_seed)

oracle = BiometricOracle(center, config, rng=rng)
print(oracle.verify(q))  # True, brzeg należy do obszaru akceptacji
print(oracle.query_count)  # 1

end = np.array([1.0, 0.0], dtype=np.float64)
print(bisect_sphere_segment(center, center, end, config))  # (0.5, 0.5)
```

`bisect_sphere_segment` zwraca przedział parametru `t` wzdłuż zadanego
odcinka. W tym przykładzie przecięcie wypada dokładnie w połowie odcinka.
