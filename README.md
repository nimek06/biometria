# Symulator szumu decyzyjnego w biometrii

Szkielet projektu badawczego opisanego w pliku PDF. Docelowo pozwoli porównywać
zachowanie syntetycznej wyroczni progowej przy różnych poziomach szumu oraz
przygotowywać metryki i wykresy do eksperymentów.

## Zakres

- Eksperymenty działają lokalnie na danych syntetycznych.
- Projekt nie łączy się z systemami uwierzytelniania i nie pobiera prawdziwych
  embeddingów ani danych biometrycznych.
- Moduły są na razie szkieletem — algorytmy i eksperymenty należy uzupełnić
  osobno, zgodnie z wymaganiami projektu.

## Struktura

```text
.
├── data/
│   └── generated/         # lokalne dane syntetyczne (nie są wersjonowane)
├── reports/               # miejsce na wykresy i wyniki eksperymentów
├── src/
│   └── biometric_sim/
│       ├── attacks.py     # interfejsy strategii porównawczych
│       ├── config.py      # konfiguracja eksperymentów
│       ├── data.py        # generowanie syntetycznych wektorów
│       ├── experiments.py # uruchamianie serii eksperymentów
│       ├── metrics.py     # metryki jakości i użyteczności
│       ├── oracle.py      # symulowana wyrocznia progowa
│       └── visualization.py
├── tests/
├── app.py                 # opcjonalny panel Streamlit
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

Dodatek `ui` instaluje opcjonalny Streamlit. Główne zależności naukowe to NumPy,
SciPy, Matplotlib i scikit-learn.

## Kolejność prac

1. Uzupełnić symulowaną wyrocznię oraz konfigurację szumu.
2. Dodać eksperymenty i wizualizację geometrii w 2D.
3. Przygotować syntetyczne dane 512D oraz metryki.
4. Porównać warianty eksperymentu z użyciem PCA i aproksymacji LSQ.
5. Wygenerować wykresy wynikowe; opcjonalnie rozbudować `app.py`.

Wyniki należy zapisywać w `reports/`, a wygenerowane lokalnie dane — w
`data/generated/`.
