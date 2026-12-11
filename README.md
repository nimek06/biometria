# Symulator ataku 1-bitowego i obrony szumem decyzyjnym w biometrii

Lokalny symulator badawczy oparty na pracy *„Reconstructing Protected Biometric Templates from Binary Authentication Results”* (Rahimi i in., 2025) oraz jej kontynuacji (`arXiv:2610.25118`, 2026).

## Zakres i ograniczenia

- **Wyłącznie dane syntetyczne:** wszystkie wektory populacji, próbki autentyczne i impostorzy są generowane lokalnie w NumPy z kontrolowaną anizotropią na hipersferze jednostkowej.
- **Brak integracji z rzeczywistymi systemami:** projekt nie łączy się z żadnym systemem uwierzytelniania i nie przetwarza prawdziwych szablonów ani embeddingów biometrycznych.
- **Ograniczenie interpretacji:** wyniki na danych syntetycznych służą celom dydaktycznym i porównawczym — nie pozwalają bezpośrednio wnioskować o bezpieczeństwie ani skuteczności konkretnego produkcyjnego systemu biometrycznego.

## Struktura projektu

```text
.
├── data/
│   └── generated/         # lokalne dane syntetyczne (.npz, nie wersjonowane)
├── reports/               # wykresy PNG oraz tabele CSV/JSON z konfiguracją i seedem
├── src/
│   └── biometric_sim/
│       ├── attacks.py     # Alg. 1 (uśrednianie), Alg. 2 (bisekcja+solve), PCA, LSQ
│       ├── config.py      # konfiguracja ExperimentConfig (serializowalna)
│       ├── data.py        # generator anizotropowej populacji 512D i próbek
│       ├── experiments.py # orkiestracja eksperymentów (Moduły 1–5) i eksport CSV/JSON
│       ├── metrics.py     # błąd rekonstrukcji, FRR/FMR (ISO/IEC 19795-1), kalibracja T
│       ├── oracle.py      # lokalna wyrocznia progowa BiometricOracle (T + ε)
│       └── visualization.py # generowanie 4 wykresów wynikowych
├── tests/                 # testy jednostkowe konfiguracji, wyroczni, ataków i metryk
├── app.py                 # opcjonalny panel interaktywny Streamlit
└── pyproject.toml
```

## Przygotowanie środowiska

Wymagany jest Python 3.10 lub nowszy.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,ui]"
pytest
```

Dodatek `ui` jest opcjonalny i instaluje Streamlit. Bez niego wszystkie moduły eksperymentalne i wykresy działają w czystym `numpy` + `matplotlib`.

## Uruchomienie eksperymentów i wykresów

Aby wygenerować wszystkie 4 wykresy (`chart1_geometry_2d.png` – `chart4_arms_race_lsq.png`) oraz pliki tabelaryczne CSV/JSON w katalogu `reports/`:

```bash
PYTHONPATH=src python -m biometric_sim.experiments
```

Aby uruchomić opcjonalny panel interaktywny (po instalacji dodatku `ui`):

```bash
streamlit run app.py
```

## Zaimplementowane moduły

1. **Moduł 1 — Geometria 2D:** `BiometricOracle` (z szumem $T + \varepsilon$ i licznikiem `query_count`), atak bazowy (Algorithm 2) oraz Wykres 1 (bez szumu vs z szumem).
2. **Moduł 2 — Symulacja 512D i punkt odniesienia:** generator 1000 wektorów 512D (ok. 95% wariancji w pierwszych 50 wymiarach, normalizacja na hipersferę) oraz naiwne uśrednianie (Algorithm 1).
3. **Moduł 3 — Obrona szumem decyzyjnym ($T + \varepsilon$) i FRR/FMR:** kalibracja progu $T$ pod zadany FMR (np. 1%) oraz sweep $\sigma \in [0, 0{,}2 \cdot T]$ z zapisem mianowników FRR/FMR i pełnej konfiguracji.
4. **Moduł 4 — Wiedza a priori (PCA):** dopasowanie PCA na zbiorze tła (z pominięciem ofiary) i bisekcja w $m$-wymiarowej podprzestrzeni ($m \in \{32, 64, 128\}$).
5. **Moduł 5 — Aproksymacja LSQ (`np.linalg.lstsq`):** wariant niskiego budżetu (poniżej $d + 1$) oraz wariant anty-szumowy (nadokreślony układ 700–1500 punktów).
6. **Moduł 6 — Wykresy 1–4 i panel Streamlit:** wizualizacje w `reports/` oraz interaktywny `app.py`.
