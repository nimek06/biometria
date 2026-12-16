# Symulator ataku 1-bitowego i obrony szumem decyzyjnym

Projekt zespołowy na kierunku Informatyka Algorytmiczna na Politechnice
Wrocławskiej. Odtwarzamy w lokalnej symulacji atak rekonstrukcyjny z pracy
Rahimi i in. *Reconstructing Protected Biometric Templates from Binary
Authentication Results* (IJCB 2025, arXiv:2601.17620) oraz jej kontynuacji
(arXiv:2610.25118). Badamy też obronę szumem decyzyjnym (T + ε) i dwa
usprawnienia ataku: wiedzę a priori (PCA) i aproksymację LSQ.

Warstwę szyfrowania zastępuje wyrocznia, która zwraca tylko `True`/`False`.
Wszystkie dane są syntetycznymi wektorami NumPy.

## Zakres i ograniczenia

- Projekt nie łączy się z żadnym systemem uwierzytelniania i nie używa
  prawdziwych szablonów ani embeddingów twarzy.
- Populacja 512D to wektory z rozkładu normalnego o silnie nierównomiernej
  wariancji (ok. 95% w pierwszych 50 wymiarach), znormalizowane do normy 1.
  Imituje anizotropię embeddingów, ale nią nie jest. Wyniki nie pozwalają
  wnioskować o skuteczności ataku ani obrony w rzeczywistym systemie.
- Wyrocznia używa wyłącznie odległości L2. Wariant cosinusowy nie jest
  zaimplementowany.
- Punkt startowy ataku `c` jest próbką autentyczną, więc sam przechodzi
  weryfikację (‖f − c‖ ≤ T). Dlatego oprócz `within_threshold` porównujemy
  błąd rekonstrukcji ‖f − f̂‖₂, a nie tylko to, czy f̂ wpada w kulę T.

## Instalacja i testy

Wymagany jest Python 3.10 lub nowszy. Polecenia uruchom w katalogu głównym
repozytorium.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,ui]"
python -m pytest
```

Minimalne wersje bibliotek z `pyproject.toml` są wymagane, np. systemowy
matplotlib 3.6 nie obsługuje legendy `loc="outside ..."` z wykresu 3.

## Uruchamianie

| Polecenie | Co robi |
| --- | --- |
| `make figures` | Cztery wykresy wynikowe w 64D (kilka sekund) |
| `make figures-full` | Cztery wykresy wynikowe w 512D (ok. minuty) |
| `make ui` | Panel Streamlit z suwakami |
| `make demo`, `make experiment` | Demonstracje ataku w 2D (Moduł 1) |
| `make person-b-quick`, `make person-b` | Raporty Modułów 2 i 3 (tabele, HTML, PNG) |
| `make test` | Testy pytest |

Panel nie przeładowuje się sam po zmianie kodu: zatrzymaj go (Ctrl+C) i uruchom
`make ui` ponownie.

Bez `make` (np. Windows PowerShell) uruchom skrypt bezpośrednio:

```bash
PYTHONPATH=src python scripts/wykresy.py --preset quick   # Linux / macOS
```

```powershell
$env:PYTHONPATH="src"; python scripts/wykresy.py --preset quick
```

`scripts/wykresy.py` zapisuje wyniki w `reports/wykresy_<preset>_<czas>/`:
cztery pliki PNG oraz podkatalogi z `config.json` i `results.csv` każdego
eksperymentu (format opisany w [INTERFACES.md](INTERFACES.md)). Zapisany
eksperyment można odtworzyć z samego `config.json`:

```python
from biometric_sim import load_experiment_run, reproduce_experiment

run_dir = "reports/wykresy_quick_<czas>/query_efficiency"
assert reproduce_experiment(run_dir).rows == load_experiment_run(run_dir).rows
```

## Wykresy wynikowe

1. **Geometria 2D**: okrąg akceptacji, strzały bisekcji z punktu startowego,
   punkty brzegowe i estymata środka; bez szumu oraz z szumem σ = 0,1·T.
2. **Dokładność w 512D**: błąd ‖f − f̂‖₂ w funkcji liczby zapytań dla
   uśredniania (Algorithm 1), ataku bazowego (Algorithm 2), LSQ z małą liczbą
   punktów i bisekcji w podprzestrzeni PCA.
3. **Obrona szumem**: błąd Algorithm 2 oraz FRR i FMR w funkcji σ.
4. **Wyścig zbrojeń**: jak nadmiarowe punkty brzegowe w `lstsq` odzyskują
   precyzję przy zaszumionym progu, w pełnej przestrzeni i w podprzestrzeni PCA.

Na każdym wykresie podana jest liczba prób; punkty to mediany, pasma to
rozstęp międzykwartylowy.

### Wyniki dla 512D

`make figures-full`, seed 42, 3 próby, T = 1,089 skalibrowane na FMR = 1%,
20 kroków bisekcji. Podajemy medianę błędu ‖f − f̂‖₂.

| Metoda | Zapytania | Błąd (σ = 0) |
| --- | ---: | ---: |
| Algorithm 1 (uśrednianie) | 10 260 | 0,89 |
| LSQ, n = 400 < d+1 | 8 001 | 0,40 |
| PCA, m = 64 | 1 301 | 0,20 |
| PCA, m = 128 | 2 581 | 0,19 |
| Algorithm 2 (d+1 = 513 punktów) | 10 261 | 8·10⁻⁴ |

| σ / T | Algorithm 2 | LSQ, n = 1539 | PCA m = 64, n = 520 | FRR | FMR |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 8·10⁻⁴ | 1·10⁻⁵ | 0,20 | 0,0% | 0,6% |
| 0,05 | 54 | 1,01 | 0,30 | 0,2% | 1,0% |
| 0,10 | 43 | 1,90 | 0,42 | 2,8% | 2,6% |
| 0,20 | 211 | 4,15 | 0,73 | 14,8% | 9,7% |

Wnioski z symulacji:

- Bez szumu PCA osiąga błąd 0,20 przy ok. 8 razy mniejszej liczbie zapytań niż
  Algorithm 2, ale nie schodzi poniżej tej wartości: składowa szablonu spoza
  m głównych kierunków pozostaje nieznana.
- Już σ = 0,05·T niszczy dokładny układ Algorithm 2 (błąd rośnie o kilka
  rzędów wielkości), przy niewielkim wzroście FRR i FMR.
- Nadmiarowe punkty w `lstsq` częściowo odzyskują precyzję. W pełnej
  przestrzeni 1539 punktów wystarcza tylko przy małym szumie. W podprzestrzeni
  PCA układ ma 64 niewiadome, więc 520 punktów utrzymuje błąd poniżej T aż do
  σ = 0,2·T, kiedy obrona kosztuje już ok. 15% FRR.

## Usprawnienia ataku (Moduły 4 i 5)

Oba usprawnienia realizuje funkcja `algorithm2_lstsq` w `attacks.py`:

- **PCA** (`basis=fit_pca_basis(background, m)`): PCA dopasowane do zbioru
  tła, który nie zawiera ofiary. Kierunki bisekcji losujemy w podprzestrzeni
  rozpiętej przez m głównych składowych, a układ ma m zamiast d niewiadomych.
  Estymata leży w `c + span(P)`, więc składowa `f − c` spoza podprzestrzeni
  zostaje błędem, którego nie da się usunąć większą liczbą zapytań.
- **LSQ** (`n_points=n`): środek sfery wyznaczamy z n punktów brzegowych
  przez `np.linalg.lstsq` (funkcja `fit_sphere_center`). Dla n < d+1 układ
  jest niedookreślony i lstsq zwraca rozwiązanie najbliższe punktowi
  startowemu. Dla n > d+1 układ jest nadokreślony i błędy promienia wywołane
  szumem ε się uśredniają.

Bazowy `algorithm2` (Osoba A) korzysta z tych samych funkcji pomocniczych
`find_start_point` i `collect_boundary_points`.

## Konfiguracja

| Parametr | Domyślnie | Znaczenie |
| --- | --- | --- |
| `dimension` | `512` | Liczba współrzędnych wektora. |
| `threshold` | `0.5` | Promień obszaru akceptacji w jednostkach L2 (w eksperymentach 512D kalibrowany na FMR = 1%). |
| `noise_sigma` | `0.0` | Odchylenie standardowe szumu dodawanego do progu. |
| `random_seed` | `42` | Ziarno, z którego wyprowadzane są niezależne strumienie losowości. |
| `bisection_steps` | `20` | Liczba kroków bisekcji na jeden punkt brzegowy. |

## Struktura

```text
.
├── app.py                  # panel Streamlit: układ zakładek
├── docs/                   # definicje metryk i literatura (Osoba B)
├── scripts/
│   ├── wykresy.py          # cztery wykresy wynikowe + CSV/JSON
│   ├── run_person_b.py     # raporty Modułów 2 i 3
│   ├── run_demo.py         # demo ataku 2D
│   └── eksperymenty.py     # seria eksperymentów 2D
├── src/biometric_sim/
│   ├── attacks.py          # Algorithm 1, Algorithm 2, PCA i lstsq
│   ├── config.py           # ExperimentConfig
│   ├── data.py             # syntetyczna populacja z anizotropią
│   ├── experiments.py      # eksperymenty, zapis i odtwarzanie wyników
│   ├── geometry.py         # bisekcja odcinka względem hipersfery
│   ├── metrics.py          # FRR, FMR, błąd rekonstrukcji, kalibracja progu
│   ├── numerics.py         # bisekcja, punkty na hipersferze, układy liniowe
│   ├── oracle.py           # wyrocznia progowa z opcjonalnym szumem
│   ├── panel/              # zakładki panelu, po jednym module na zakładkę
│   ├── reporting.py        # tabele i raport HTML
│   └── visualization.py    # wykresy
├── tests/
├── data/generated/         # lokalne dane (pomijane przez git)
└── reports/                # wyniki i wykresy (pomijane przez git)
```

## Podział pracy

| Osoba | Zakres |
| --- | --- |
| A | Konfiguracja, wyrocznia, Algorithm 2, geometria 2D (Moduł 1) |
| B | Populacja 512D, Algorithm 1, metryki FRR/FMR, obrona szumem (Moduły 2, 3) |
| C | PCA i LSQ, wykresy wynikowe, panel Streamlit, README (Moduły 4, 5, 6) |

Szczegóły: [PLAN_PRACY.md](PLAN_PRACY.md), kontrakt interfejsów:
[INTERFACES.md](INTERFACES.md), metryki i literatura:
[docs/METRYKI_I_LITERATURA_B.md](docs/METRYKI_I_LITERATURA_B.md).
