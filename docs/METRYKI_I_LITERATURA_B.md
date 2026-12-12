# Metryki, kalibracja progu i literatura — dokumentacja Osoby B (Moduły 2 i 3)

Dokument podsumowuje definicje metryk biometrycznych, zasady raportowania mianowników,
uzasadnienie parametrów generatora populacji 512D oraz protokół odtwarzalności
przyjęty w modułach `data.py`, `metrics.py`, `attacks.py` (Algorithm 1) oraz
`experiments.py`.

---

## 1. Definicje metryk biometrycznych (ze źródłami)

### 1.1. FMR / FAR oraz FRR (ISO/IEC 19795-1:2021)

Zgodnie z normą **ISO/IEC 19795-1:2021** (*Information technology — Biometric performance testing and reporting — Part 1: Principles and framework*):

- **FMR (False Match Rate)** — odsetek porównań impostorów (dwóch różnych tożsamości),
  które zostały błędnie zaakceptowane przez algorytm porównujący jako dopasowanie:
  $$\mathrm{FMR} = \frac{\text{false\_match\_count}}{\text{impostor\_count}} = \frac{\sum_{j=1}^{N_I} \mathbb{1}[\text{verify}(q_j^{\text{imp}}) = \text{True}]}{N_I}$$
- **FRR (False Reject Rate)** — odsetek prób autentycznych (tej samej tożsamości),
  które zostały błędnie odrzucone (w trybie bez błędów akwizycji FTA = 0 odpowiada
  wskaźnikowi FNMR — *False Non-Match Rate*):
  $$\mathrm{FRR} = \frac{\text{false\_reject\_count}}{\text{genuine\_count}} = \frac{\sum_{i=1}^{N_G} \mathbb{1}[\text{verify}(q_i^{\text{gen}}) = \text{False}]}{N_G}$$

> **Uwaga terminologiczna (FAR vs FMR):** W starszej literaturze spotyka się zamiennie
> nazwę **FAR (False Accept Rate)**. Norma ISO/IEC 19795-1 zaleca rozróżnienie:
> **FMR** dotyczy poziomu porównania (matchera / wyroczni), natomiast **FAR** dotyczy
> całego systemu transakcyjnego (uwzględniającego wielokrotne próby oraz FTA). Ponieważ
> w naszym symulatorze badamy pojedyncze decyzje wyroczni progowej bez błędów akwizycji,
> w kodzie i raportach stosujemy ścisłe oznaczenia **FMR** oraz **FRR** (zgodnie z `INTERFACES.md`).

### 1.2. Metryki ataku rekonstrukcyjnego (Rahimi i in., 2025 / 2026)

Na podstawie prac:
1. E. Rahimi, M. Osadchy, O. Dunkelman, *Reconstructing Protected Biometric Templates from Binary Authentication Results*, IJCB 2025 (`arXiv:2601.17620`).
2. E. Rahimi, M. Osadchy, O. Dunkelman, *How Much Feedback Is Needed to Break Template Protection? The Geometric Vulnerability of Biometric Authentication*, 2026 (`arXiv:2610.25118`).

Przyjmujemy następujące miary skuteczności rekonstrukcji ukrytego szablonu $f \in \mathbb{R}^d$:

- **Błąd rekonstrukcji L2**:
  $$E = \|f - \hat{f}\|_2$$
- **Skuteczność przejścia systemu względem bazowego progu $T$** (`within_threshold`):
  $$\mathbb{1}\big[\|f - \hat{f}\|_2 \le T\big]$$
  oraz odsetek udanych włamań w serii powtórzeń (`within_threshold_rate`).
- **Koszt zapytań** (`query_count`): łączna liczba poprawnych wywołań `oracle.verify(q)`
  wykonanych w ramach danej procedury.

---

## 2. Zasady raportowania mianowników i agregacji

Zgodnie z dobrą praktyką ewaluacji biometrycznej (ISO/IEC 19795-1) oraz kontraktem `INTERFACES.md`:

1. **Jawne liczniki i mianowniki:** Każda tabela i plik `results.csv` zapisuje osobno
   `genuine_count`, `false_reject_count`, `impostor_count` oraz `false_match_count`.
   Dzięki temu od razu widać niepewność statystyczną (np. FMR = 0,1% z `1/1000` ma inną
   precyzję niż `10/10000`).
2. **Obsługa zerowego mianownika:** Gdy `genuine_count == 0` lub `impostor_count == 0`,
   odpowiednia metryka przyjmuje wartość `None` (w JSON: `null`, w CSV: puste pole).
3. **Agregacja zbiorcza (pooled):** Wskaźniki łączne z $K$ powtórzeń liczymy **wyłącznie**
   jako iloraz sum liczników i mianowników:
   $$\mathrm{FRR}_{\text{agg}} = \frac{\sum_{k=1}^K \text{FR}_k}{\sum_{k=1}^K N_{G,k}}, \qquad
     \mathrm{FMR}_{\text{agg}} = \frac{\sum_{k=1}^K \text{FM}_k}{\sum_{k=1}^K N_{I,k}}$$
   a nie jako nieważoną średnią wskaźników z pojedynczych prób.
4. **Przedziały ufności:** Do prezentacji graficznej i diagnostyki raportujemy dodatkowo
   95% przedziały ufności Wilsona (*Wilson score interval*), które zachowują się stabilnie
   również dla bardzo małych wartości FMR (bliskich 0%).
5. **Weryfikacja analityczna szumu decyzyjnego:** Dla wyroczni z progiem $T + \varepsilon$,
   gdzie $\varepsilon \sim \mathcal{N}(0, \sigma^2)$, wartości oczekiwane FRR i FMR dla danych
   odległości $d_i = \|f - q_i\|_2$ wynoszą dokładnie:
   $$\mathbb{E}[\mathrm{FRR}(\sigma)] = \frac{1}{N_G}\sum_{i=1}^{N_G} \Phi\!\left(\frac{d_i - T}{\sigma}\right), \qquad
     \mathbb{E}[\mathrm{FMR}(\sigma)] = \frac{1}{N_I}\sum_{j=1}^{N_I} \Phi\!\left(\frac{T - d_j}{\sigma}\right)$$
   gdzie $\Phi$ to dystrybuanta standardowego rozkładu normalnego. Pozwala to bezpośrednio
   porównać wyniki symulacji Monte Carlo z krzywą teoretyczną.

---

## 3. Generator populacji 512D i kalibracja progu $T$

### 3.1. Parametry populacji syntetycznej (`data.py`)

Rzeczywiste embeddingi twarzy (np. ArcFace / InsightFace, $d = 512$) leżą na hipersferze
jednostkowej $S^{511}$ i są silnie anizotropowe — zdecydowana większość wariancji skupia
się w podprzestrzeni o wymiarze ok. 40–60. W generatorze syntetycznym przyjmujemy:

- wymiar domyślny: $d = 512$,
- rozmiar zbioru tła (`background`): $1000$ wektorów (niezależnych od ofiary $f$),
- widmo wariancji: pierwsze $k = 50$ wymiarów (środek przedziału 40–60) skupia dokładnie
  **95%** wariancji z wykładniczym wygasaniem (`head_decay = 0.06`), pozostałe $462$ wymiary
  dzielą resztę 5% wariancji,
- normalizacja każdego wektora na hipersferę jednostkową ($\|x\|_2 = 1$),
- próbki autentyczne (`genuine`): zaburzenia szablonu $f$ o tej samej anizotropowej kowariancji
  rzutowane na przestrzeń styczną do sfery w punkcie $f$ (gwarantuje $\|f + s z_\perp\|_2 \ge 1$,
  brak ryzyka normy zerowej oraz realistyczny rozrzut odległości zamiast szpilki delta w 512D),
  następnie normalizowane na $S^{511}$.

### 3.2. Kalibracja progu $T$ dla zadanego FMR (`metrics.py`)

Zgodnie z `INTERFACES.md`:
- Kalibracja wykorzystuje **odrębny** zbiór syntetycznych impostorów wygenerowany z dedykowanego
  strumienia `SeedSequence([random_seed, 2])` przy wyłączonym szumie ($\sigma = 0$).
- Dla zadanego `target_fmr` (np. `0.01` = 1% lub `0.001` = 0,1%) wyznaczamy próg $T$ metodą
  kwantyla empirycznego (punkt środkowy między statystykami pozycyjnymi $d_{(k)}$ i $d_{(k+1)}$
  dla $k = \lfloor \text{target\_fmr} \cdot N_{\text{cal}} \rfloor$), dzięki czemu empiryczne FMR
  na zbiorze kalibracyjnym spełnia $\widehat{\mathrm{FMR}}_{\text{cal}} \le \text{target\_fmr}$.
- Wszystkie poziomy szumu $\sigma \in [0, 0.2 \cdot T]$ w serii obrony porównywane są przy tym
  samym bazowym progu $T$.

---

## 4. Ograniczenia

Wszystkie eksperymenty działają wyłącznie lokalnie na danych syntetycznych wygenerowanych
z użyciem NumPy. Wyniki pozwalają poprawnie odtworzyć i zbadać mechanizm geometryczny ataku
1-bitowego oraz kompromis użyteczność–bezpieczeństwo dla szumu decyzyjnego $T + \varepsilon$,
jednak **nie pozwalają wnioskować o skuteczności ani bezpieczeństwie żadnego rzeczywistego
systemu biometrycznego**.
