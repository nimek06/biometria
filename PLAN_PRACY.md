# Plan pracy zespołu — symulator ataku 1-bitowego i obrony szumem decyzyjnym

Na podstawie pliku *Plan projektu – Symulator ataku 1-bitowego i obrony szumem
decyzyjnym* oraz artykułu „Reconstructing Protected Biometric Templates from
Binary Authentication Results” (Rahimi i in., 2025) i jego kontynuacji
(arXiv:2610.25118, 2026).

## 1. Cel i zakres

Odtworzyć w kontrolowanym, lokalnym środowisku symulacyjnym mechanizm
1-bitowego ataku rekonstrukcyjnego na chroniony szablon biometryczny,
zwizualizować jego geometrię, przetestować obronę szumem decyzyjnym (T + ε)
oraz zbadać dwa usprawnienia ataku (wiedza a priori / PCA oraz aproksymacja
LSQ).

Warstwa szyfrowania (FHE) jest zastąpiona lekką **wyrocznią** zwracającą
wyłącznie `True`/`False` na podstawie odległości od ukrytego szablonu `f`.
Eksperymenty działają wyłącznie na danych **syntetycznych** generowanych przez
zespół. Projekt nie łączy się z żadnym systemem uwierzytelniania, nie pobiera
prawdziwych szablonów ani embeddingów i służy celom dydaktycznym — odtworzeniu
opublikowanego ataku na własnej, syntetycznej wyroczni.

### Moduły (za PDF)

1. **Moduł 1** — wizualizacja 2D geometrii ataku.
2. **Moduł 2** — symulacja 512D i punkt odniesienia (uśrednianie).
3. **Moduł 3** — obrona szumem decyzyjnym (T + ε) i metryki FRR/FMR.
4. **Moduł 4** — usprawnienie 1: wiedza a priori (PCA).
5. **Moduł 5** — usprawnienie 2: aproksymacja LSQ (`lstsq`).
6. **Moduł 6** — wykresy wynikowe i opcjonalny panel.

## 2. Podział odpowiedzialności

Każda osoba odpowiada za swoje moduły, testy i krótką notatkę z wynikami.
Zmiany integrujemy przez pull request z przeglądem co najmniej jednej innej
osoby.

| Osoba | Główna odpowiedzialność | Moduły | Pliki / rezultaty |
|---|---|---|---|
| **Osoba A — wyrocznia, atak bazowy, geometria 2D** | Konfiguracja, wyrocznia progowa z szumem, rdzeń ataku binarnego (bisekcja + układ liniowy), wizualizacja 2D. | 1 | `config.py`, `oracle.py`, `attacks.py` (rdzeń), część `visualization.py`, testy wyroczni i ataku |
| **Osoba B — dane 512D, metoda bazowa, obrona i metryki** | Generator populacji z anizotropią, metoda uśredniania, metryki (błąd, zapytania, FRR/FMR), eksperyment obrony szumem. | 2, 3 | `data.py`, `metrics.py`, część `experiments.py`, testy metryk, wyniki CSV/JSON |
| **Osoba C — usprawnienia, wykresy, panel** | PCA i LSQ, wykresy wynikowe 2–4, panel Streamlit, README i prezentacja. | 4, 5, 6 | rozszerzenie `attacks.py`, `visualization.py`, `app.py`, `reports/`, README |

**Wspólne:** uzgodnienie interfejsów i definicji metryk przed implementacją,
przegląd zmian, uruchomienie testów oraz przygotowanie prezentacji.

## 3. Szczegółowy zakres osób

### Osoba A — wyrocznia, atak bazowy i geometria 2D (Moduł 1)

- `BiometricOracle`: przechowuje ukryty szablon `f` i próg `T`, zlicza wszystkie
  zapytania (`query_count`), udostępnia `verify(q)`:
  - bez obrony: `‖f − q‖₂ ≤ T`;
  - z obroną: losuje ε ~ N(0, σ²) i sprawdza `‖f − q‖₂ ≤ T + ε`.
  - Opcjonalnie wariant cosinusowy na sferze jednostkowej.
- Rozbudowa `ExperimentConfig`: liczba kroków bisekcji (domyślnie 20), wybór
  miary odległości, poziom szumu, seed.
- Atak bazowy (Algorithm 2): start z punktu `c` wewnątrz obszaru TAK, losowy
  kierunek jednostkowy, bisekcja do punktu brzegowego `q_i`, zebranie d+1
  punktów, odjęcie równań sfer (skrócenie `‖f‖²` i `T²`), `np.linalg.solve`.
- **Wykres 1 (geometria 2D):** okrąg o promieniu T, promienie strzałów
  bisekcji, punkty brzegowe, nałożenie `f̂` na `f`; osobno wariant bez szumu i
  „rozjechany” z szumem ε.
- **Testy:** zachowanie wyroczni przy σ=0, poprawność `query_count`,
  rekonstrukcja w 2D i 512D bez szumu z błędem bliskim 0, walidacja parametrów.
- **Literatura:** opis modelu weryfikacji, pseudokody z arXiv:2610.25118
  (Algorithm 1 i 2).

### Osoba B — dane 512D, metoda bazowa, obrona i metryki (Moduły 2 i 3)

- Generator populacji: ~1000 wektorów 512D z silnie nierównomierną kowariancją
  (ok. 95% wariancji w pierwszych 40–60 wymiarach), znormalizowanych na
  hipersferze jednostkowej. Próbki autentyczne (mały rozrzut wokół `f`) oraz
  impostorzy. Zapis do `data/generated/` (nie wersjonowane).
- Metoda odniesienia (Algorithm 1): naiwne uśrednianie zaakceptowanych próbek.
- Metryki: błąd rekonstrukcji `‖f − f̂‖₂`, liczba zapytań do wyroczni,
  skuteczność przejścia (czy `f̂` wpada w kulę T), FRR i FMR; kalibracja progu
  T dla ustalonego FMR (np. 1% / 0,1%).
- Eksperyment obrony: siatka σ od 0 do ok. 0,2·T; dla każdego σ pomiar błędu
  ataku, odsetka udanych włamań oraz krzywych FRR/FMR. Wyniki w formacie
  tabelarycznym z zapisaną konfiguracją i seedem (`reports/`).
- **Testy:** metryki na małych, ręcznie sprawdzalnych przykładach;
  odtwarzalność wyników z zapisanej konfiguracji.
- **Literatura:** definicje FAR/FMR i FRR ze źródłem, sposób raportowania
  mianowników.

### Osoba C — usprawnienia, wykresy i panel (Moduły 4, 5, 6)

- **Usprawnienie 1 (PCA):** dopasowanie PCA do publicznego zbioru tła (z
  pominięciem ofiary), średnia μ i m głównych składowych P (m ∈ {32, 64, 128});
  bisekcja w podprzestrzeni P i rozwiązanie mniejszego układu m równań.
- **Usprawnienie 2 (LSQ, `np.linalg.lstsq`):**
  - wariant małego budżetu: rosnąca liczba punktów brzegowych (50, 100, 200,
    400 — poniżej d+1) i sprawdzenie, przy jakiej liczbie zapytań `f̂`
    przechodzi autoryzację;
  - wariant anty-szumowy: przy włączonym σ zebranie nadmiarowych punktów
    (800–1500) i rozwiązanie układu nadokreślonego, pokazujące, jak kontratak
    niweluje obronę szumem.
- **Wykresy wynikowe (2–4):**
  2. porównanie dokładności 512D: uśrednianie vs atak bazowy vs PCA + LSQ (oś X:
     liczba zapytań, oś Y: błąd w skali log);
  3. skuteczność obrony szumem: błąd ataku oraz krzywe FRR/FMR w funkcji σ;
  4. „wyścig zbrojeń”: nadokreślone LSQ vs zaszumiony próg.
- Panel Streamlit (`app.py`) z suwakami (wymiar, kroki bisekcji, σ, liczba
  składowych PCA, włączenie LSQ); jasny komunikat przy braku zależności `ui`.
- Aktualizacja README: zakres, ograniczenia, sposób uruchomienia; materiały do
  prezentacji.

## 4. Kolejność i zależności

1. **Etap 0 (wszyscy, przed podziałem):** uzgodnić kontrakt interfejsów —
   format wektora, miara odległości, interpretacja progu, nazwy metryk,
   format zapisywanych wyników, stałe seedy generatorów.
2. **Osoba A** dostarcza wyrocznię i atak bazowy — wymagane przez B i C.
3. **Osoba B** dostarcza dane 512D i metryki — wymagane przez eksperymenty
   obrony i przez wykresy Osoby C.
4. **Osoba C** może wcześniej przygotować format wykresów i panelu, ale
   finalizuje je po wynikach z Modułów 2–3 oraz usprawnieniach.
5. **Etap końcowy (wszyscy):** integracja w świeżym środowisku wg README,
   uruchomienie testów, zgodność tabel i wykresów z definicjami metryk,
   usunięcie lokalnych danych i cache, przygotowanie prezentacji.

## 5. Checklista materiałów

- [ ] PDF planu + artykuły bazowe (arXiv:2601.17620, arXiv:2610.25118) z
      pseudokodami i parametrami (np. 20 kroków bisekcji, FMR 1% / 0,1%).
- [ ] Definicje FAR/FMR i FRR ze źródłem.
- [ ] Uzgodniona miara odległości, próg i metoda jego kalibracji.
- [ ] Parametry generatora populacji (wymiar, liczebność, anizotropia) i ich
      uzasadnienie.
- [ ] Zakres poziomów szumu σ oraz liczba prób na punkt.
- [ ] Kontrakt modułów i format wyników.
- [ ] Wymagania prezentacji: czas, liczba slajdów, format wykresów.
- [ ] Licencje ewentualnych zewnętrznych źródeł i bibliotek.
- [ ] Opis ograniczeń: dane syntetyczne nie pozwalają wnioskować o
      skuteczności ani bezpieczeństwie rzeczywistego systemu.

## 6. Kryteria ukończenia

- Projekt instaluje się i uruchamia według README; testy przechodzą.
- Co najmniej jeden zestaw wyników można odtworzyć z zapisanej konfiguracji
  i seeda.
- Powstały 4 wykresy z PDF; osie, jednostki i liczebność prób są opisane,
  dane oznaczone jako syntetyczne.
- README jasno podaje zakres, ograniczenia i sposób uruchomienia.

## 7. Organizacja pracy zespołowej

- Każde zadanie kończy się kodem/artefaktem oraz testem lub przeglądem.
- Przed implementacją uzgodnić nazwy parametrów i typy wyników.
- Jedna osoba scala zmiany po przeglądzie przez co najmniej jedną inną osobę.
- Nie commitować danych osobowych, embeddingów, sekretów, środowisk wirtualnych
  ani wygenerowanych plików tymczasowych.
- Przy rozbieżnych wynikach między uruchomieniami najpierw sprawdzić seed,
  konfigurację, liczebność próbek i definicję metryki.
