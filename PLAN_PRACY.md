# Plan pracy zespołu — symulator szumu decyzyjnego

## 1. Cel i zakres

Zbudować w Pythonie powtarzalną, lokalną demonstrację tego, jak losowe
zaburzanie progu wpływa na decyzje **syntetycznego** systemu weryfikacji.
Projekt ma pokazać kompromis pomiędzy stabilnością decyzji a odsetkiem
błędnych odrzuceń i akceptacji oraz przygotować czytelne wykresy do prezentacji.

Eksperymenty korzystają wyłącznie z danych wygenerowanych przez zespół. Nie
łączą się z usługami uwierzytelniania, nie używają prawdziwych szablonów ani
embeddingów biometrycznych i nie implementują metod odtwarzania ukrytych
szablonów z odpowiedzi systemu. Warianty PCA można wykorzystać wyłącznie do
opisu syntetycznych danych populacji, nie do kierowania rekonstrukcją.

## 2. Podział odpowiedzialności

Każda osoba odpowiada za swój moduł, testy i krótką notatkę z wynikami. Zmiany
integrujemy przez pull request lub wzajemny przegląd kodu.

| Osoba | Główna odpowiedzialność | Pliki / rezultaty |
|---|---|---|
| **Osoba A — model i dane** | Konfiguracja, syntetyczny model decyzji, generator populacji i próbek autentycznych/impostorów. | `config.py`, `oracle.py`, `data.py`, testy modelu i generatora |
| **Osoba B — eksperymenty i metryki** | Plan eksperymentów, powtarzalne uruchomienia dla poziomów szumu, obliczanie FAR/FRR oraz podsumowań. | `experiments.py`, `metrics.py`, testy metryk, wyniki CSV/JSON |
| **Osoba C — wizualizacja i prezentacja** | Wykresy, opcjonalny panel, README i materiały do demonstracji. | `visualization.py`, `app.py`, `reports/`, instrukcja uruchomienia |

**Wspólne:** uzgodnienie definicji metryk i formatu danych przed implementacją,
przegląd zmian, uruchomienie testów oraz przygotowanie prezentacji.

## 3. Etapy realizacji

### Etap 0 — Ustalenie zakresu i wspólnego interfejsu

**Wszyscy**

- Potwierdzić, że eksperyment jest lokalny i używa wyłącznie danych syntetycznych.
- Uzgodnić format wektora, odległość, interpretację progu oraz nazwy metryk.
- Ustalić interfejs funkcji/modułów i format zapisywanych wyników, zanim prace
  się rozdzielą.
- Przyjąć stałe ziarna generatorów losowych, aby wyniki dało się odtworzyć.

**Do zebrania / decyzje**

- Definicja wyniku „autentyczny” i „impostor” w modelu syntetycznym.
- Wybrana miara odległości i sposób kalibracji progu dla danych syntetycznych.
- Zakres wymiarów i liczebności próbek, które komputer zespołu obsłuży szybko.
- Lista poziomów szumu, zapisana jako wartości względem progu.
- Jednoznaczne definicje FAR/FMR i FRR oraz sposób raportowania mianowników.

**Rezultat:** krótka specyfikacja interfejsów i założeń w opisie PR lub README.

### Etap 1 — Przegląd źródeł i definicji

**Osoba A:** opis modelu weryfikacji i generowania danych syntetycznych.  
**Osoba B:** definicje FAR/FMR, FRR, kalibracji progu i porównania wyników.  
**Osoba C:** wymagania dotyczące wykresów, narracji i demonstracji.

**Materiały do zebrania**

- Artykuł bazowy wskazany w PDF oraz materiały uzupełniające potrzebne do
  poprawnego opisu problemu.
- Wiarygodne źródło definicji FAR/FMR i FRR.
- Krótki słownik pojęć: próg, szum, próbka autentyczna, impostor, FAR/FMR, FRR.
- Informacja, które parametry z literatury są tylko kontekstem, a które są
  rzeczywiście badane w naszej symulacji.

Nie kopiować cudzych implementacji ani danych bez sprawdzenia licencji i
warunków użycia. Do głównego eksperymentu nie pobierać zdjęć ani embeddingów.

**Rezultat:** bibliografia i jednostronicowy opis założeń do prezentacji.

### Etap 2 — Syntetyczny model i testy

**Osoba A**

- Uzupełnić konfigurację, generator danych i lokalny model decyzji.
- Dodać tryb bez szumu i z losowym szumem progu.
- Umożliwić ustawienie ziarna losowego dla odtwarzalnych testów.
- Walidować wejście (wymiar, próg, poziom szumu) i zgłaszać błędne parametry.
- Dodać testy przypadków brzegowych oraz zachowania dla zerowego szumu.

**Rezultat:** model działa niezależnie od interfejsu i ma testy jednostkowe.

### Etap 3 — Eksperymenty i metryki

**Osoba B**

- Uzgodnić z Osobą A kontrakt wejścia/wyjścia i nie duplikować logiki modelu.
- Uruchamiać syntetyczne próby dla ustalonych poziomów szumu i progu.
- Mierzyć liczbę prób, błędne odrzucenia próbek autentycznych oraz błędne
  akceptacje próbek impostorów.
- Zapisywać wyniki w tabelarycznym formacie wraz z konfiguracją i seedem.
- Dodać testy dla małych, ręcznie sprawdzalnych przykładów metryk.

**Rezultat:** powtarzalne wyniki, które można niezależnie przeliczyć z tabeli.

### Etap 4 — Wykresy i demonstracja

**Osoba C**

- Przygotować wykres FAR/FMR i FRR w funkcji poziomu szumu.
- Dodać prostą wizualizację 2D wyłącznie dla ilustracji stochastycznych decyzji
  i progu; bez przedstawiania lub wyznaczania rekonstruowanego szablonu.
- Opisać osie, jednostki, liczebność prób, seed oraz zakres niepewności, jeśli
  jest raportowany.
- Opcjonalnie dodać panel Streamlit do zmiany parametrów symulacji.
- Upewnić się, że brak opcjonalnych zależności daje jasny komunikat.

**Rezultat:** wykresy zapisane w `reports/` i działająca demonstracja lub
statyczny zestaw wykresów.

### Etap 5 — Integracja, przegląd i odbiór

**Wszyscy**

- Uruchomić instalację projektu w świeżym środowisku zgodnie z README.
- Uruchomić testy i sprawdzić, czy skrypty zapisują wyniki w ustalonym miejscu.
- Sprawdzić zgodność tabel i wykresów z definicjami metryk.
- Sprawdzić, czy wyniki mają zapisane parametry i ziarno losowe.
- Usunąć z repozytorium lokalne dane, cache i pliki środowiska wirtualnego.
- Przygotować krótką prezentację: pytanie badawcze, model, wyniki, ograniczenia.

**Kryteria ukończenia**

- Projekt można zainstalować i uruchomić według instrukcji.
- Testy przechodzą.
- Co najmniej jeden zestaw wyników można odtworzyć na podstawie zapisanej
  konfiguracji.
- Wykresy mają podpisane osie, jednostki i opisują dane syntetyczne.
- README jasno podaje zakres, ograniczenia i sposób uruchomienia.

## 4. Kolejność i zależności

1. Etap 0 musi zakończyć się przed równoległą implementacją.
2. Etap 1 można realizować równolegle z przygotowaniem wspólnego interfejsu.
3. Etap 2 dostarcza model i dane wymagane przez Etap 3.
4. Osoba C może wcześniej przygotować format wykresów, ale potrzebuje wyników
   z Etapu 3 do ich finalizacji.
5. Etap 5 zaczyna się po integracji wszystkich modułów.

## 5. Materiały i informacje do zebrania — checklista

- [ ] PDF planu projektu i artykuł bazowy (pełny tekst, dane bibliograficzne).
- [ ] Definicje FAR/FMR i FRR ze źródłem.
- [ ] Uzgodniona miara odległości, próg i metoda jego kalibracji na syntetycznych
  danych.
- [ ] Parametry generatora syntetycznych populacji i uzasadnienie ich wyboru.
- [ ] Zakres poziomów szumu oraz liczba prób dla każdego punktu.
- [ ] Kontrakt modułów i format wyników.
- [ ] Wymagania prezentacji: czas, liczba slajdów, wymagany format wykresów.
- [ ] Informacje o licencjach dla ewentualnych zewnętrznych źródeł i bibliotek.
- [ ] Krótki opis ograniczeń: dane syntetyczne nie pozwalają wnioskować o
  skuteczności ani bezpieczeństwie rzeczywistego systemu.

## 6. Obecna struktura repozytorium

Plan wykorzystuje istniejące pliki:

```text
src/biometric_sim/
├── attacks.py       # pozostaje niewykorzystanym szkieletem; bez implementacji
│                   # rekonstrukcji szablonów
├── config.py
├── data.py
├── experiments.py
├── metrics.py
├── oracle.py
└── visualization.py
tests/
app.py
reports/
data/generated/
```

W razie potrzeby można przemianować `attacks.py` na `strategies.py`, jeśli
zespół woli neutralną nazwę dla porównywanych wariantów modelu. Najpierw należy
uzgodnić to wspólnie, żeby nie powodować niepotrzebnych konfliktów w pracy.

## 7. Organizacja pracy zespołowej

- Każde zadanie kończy się kodem lub konkretnym artefaktem oraz testem/przeglądem.
- Przed rozpoczęciem implementacji uzgodnić nazwy parametrów i typy wyników.
- Jedna osoba scala zmiany po przeglądzie przez co najmniej jedną inną osobę.
- Nie commitować danych osobowych, embeddingów, sekretów, środowisk wirtualnych
  ani wygenerowanych plików tymczasowych.
- Jeśli wyniki różnią się między uruchomieniami, najpierw sprawdzić seed,
  konfigurację, liczebność próbek i definicję metryki.
