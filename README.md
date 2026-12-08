# Z4: dane z własnego silnika i pierwsze drzewo decyzyjne

**Autor:** Mateusz Groszewski · Inżynieria wiedzy i maszynowe uczenie, spotkanie 4, zadanie Z4

Dziedzina: „Co zrobić w wolnym czasie?” — baza z Z2–Z3 (`wiedza/moja_dziedzina.json`, 23 reguły, 17 klas), bez zmian.
Silnik `se/silnik.py` to kopia z lab3 (wnioskowanie w przód służy do etykietowania).

## Zawartość

| Plik | Co zawiera |
|---|---|
| `ml/generator.py` | losuje wejścia, silnik ustala decyzję → `dane.csv`, `luki.json`, `metadane.json`, `slownik_danych.md` |
| `ml/dane.csv` | 879 wierszy (1000 losowań, seed 42), 552 unikalne kombinacje wejść, 17 klas |
| `ml/luki.json` | 121 losowań bez decyzji silnika |
| `ml/slownik_danych.md` | słownik danych: kolumny, typy, dziedziny, rola (X / y / techniczna) |
| `ml/metadane.json` | seed, reguły próbkowania, liczebności klas, poziom szumu |
| `ml/podzial.py`, `ml/podzial.json` | podział trening/test (identyfikatory testu, liczebności klas w obu częściach) |
| `ml/trening.py` | Pipeline (OneHotEncoder + DecisionTreeClassifier), `export_text`, rysunek |
| `ml/drzewo_reguly.txt`, `ml/drzewo.png` | drzewo `max_depth=4` |
| `ml/drzewo_pelne_reguly.txt`, `ml/drzewo_pelne.png` | drzewo bez limitu głębokości (do porównania) |
| `ml/wyniki_treningu.json` | trafność na treningu i w CV na treningu, progi, najczęstsze pomyłki |
| `ml/entropia.py` | karta pracy zad. 1–2: entropia, Gini, zysk + zysk każdej cechy na `dane.csv` |

## Jak uruchomić (z katalogu `lab4/`)

```
pip install -r requirements.txt
python ml/generator.py          # opcjonalnie: --szum 0.10
python ml/podzial.py
python ml/trening.py            # opcjonalnie: --max-depth 6 --criterion entropy
python ml/entropia.py
```

Wszystko jest deterministyczne (seed / `random_state` = 42), więc kolejne uruchomienia dają te same pliki.

## Dane

- **X** (dane dostępne przy decyzji): `pogoda`, `wolny_czas`, `towarzystwo`, `energia`.
- **y**: `zajecie` (decyzja silnika, `label_source = rule_engine`).
- **Nie w X**: wnioski pośrednie `miejsce`, `dlugosc`, `tryb` (byłyby przeciekiem — wynikają z wnioskowania),
  `sample_id`, `regula_decyzji` (reguła wprost wskazuje klasę), `label_source`.
- **Reguły próbkowania**: cechy symboliczne równomiernie; `wolny_czas` na siatce co 0,1 h, połowa losowań z 0–1,9 h,
  połowa z 2–24 h. Przy równomiernym losowaniu 0–24 h „krótko” (0,5–2 h) to ok. 6% zakresu i 8 „krótkich” klas
  miałoby po kilka przykładów. Teraz każda klasa ma ≥ 12 niezależnych (unikalnych) przypadków;
  najmniej: piknik w parku (20 wierszy), mecz ze znajomymi (22).
- **Luki**: 121 losowań z `wolny_czas < 0,5 h` — żadna reguła `dlugosc` nie pasuje, więc silnik nie podaje decyzji
  (luka znana już z Z3, celowa).

## Podział bez przecieku

`StratifiedGroupKFold(5, shuffle=True, random_state=42)`, fold 0 = test.
Grupa = identyczna kombinacja wejść, więc powtórzone wejścia są zawsze w jednej części.
Trening: 703 wiersze (441 grup), test: 176 wierszy (111 grup), 0 wspólnych grup, wszystkie 17 klas w obu częściach,
udziały klas różnią się o mniej niż 1 p.p. **Test jest zamknięty do Z6** — `trening.py` czyta tylko identyfikatory, żeby go odłożyć.

## Drzewo

| Model | Głębokość | Liście | Trafność na treningu | CV na treningu (5 foldów, grupy) |
|---|---|---|---|---|
| `max_depth=4` | 4 | 15 | 0,952 | 0,946 |
| bez limitu | 5 | 17 | 1,000 | 0,994 |

Liczby mierzą **zgodność z etykietami silnika**, czyli to, jak dobrze drzewo odtwarza reguły — nie trafność porad
w rzeczywistości (to wymagałoby etykiet od ekspertów/użytkowników).

## Porównanie drzewo – reguły eksperta

1. **Zgodność: próg 2 h = reguła R3/R4.** Drzewo samo znalazło `wolny_czas <= 2.00` (np. planszówki/kino,
   kawa na mieście/piknik), czyli granicę „krótko”/„długo” z R3 (`wolny_czas >= 2`). Również struktura jest ta sama:
   korzeń `pogoda_ładna` ≈ R1/R2 (miejsce), potem `towarzystwo` i `energia` (R5/R6) — drzewo „odkryło” wnioski pośrednie,
   choć nie miało ich w X. Inne progi (2,05; 2,15; 2,35; 2,55; 2,65) to też granica 2 h, tylko przesunięta do środka
   najbliższej luki w danych (np. w danej gałęzi nie było przykładu z 2,0–2,6 h) — drzewo nie wie, że granica jest w 2,0.
2. **Za płytkie drzewo: `max_depth=4` gubi 2 klasy.** Gałąź „ładna + ze znajomymi” potrzebuje 3 pytań o czas
   (≥ 8 h → wyjazd za miasto, R7; ≥ 2 h; energia), a limit głębokości na to nie pozwala. „Mecz ze znajomymi” (R10)
   ląduje w liściu „gra w koszykówkę” (R14), a „piknik w parku” (R11) w „kawa na mieście” (R15) — to cała strata
   trafności (34 z 38 pomyłek w CV). Drzewo bez limitu ma głębokość 5 i dokładnie 17 liści, po jednym na klasę/regułę R7–R23.
3. **Próg 8,2 h zamiast 8 h i brak luki poniżej 0,5 h.** R7 mówi `wolny_czas >= 8`; drzewo wybrało `<= 8.20`, bo w treningu
   w tej gałęzi nie było przypadków z 8,0–8,3 h — dla 8,1 h drzewo bez limitu powie „piknik w parku” albo „mecz ze znajomymi”, a silnik „wyjazd za miasto”.
   Poniżej 0,5 h silnik nie podaje decyzji (luka), a drzewo zawsze coś przewidzi (np. 0,2 h, brzydka pogoda, sam, mało energii → „książka”),
   bo przykłady z luk nie trafiły do danych. Drzewo nie zna też pierwszeństwa R7 nad R10/R11 — odtwarza je tylko jako próg z danych.

## Ograniczenia

- Etykiety pochodzą z silnika, więc wysoka zgodność oznacza jedynie, że drzewo odtwarza reguły; nie mówi nic o jakości porad.
- Dziedzina jest mała i deterministyczna (4 cechy, reguły bez wyjątków) — drzewo bez limitu i bez szumu musi być prawie idealne.
- Progi liczbowe zależą od tego, jakie wartości wylosowano: przy innym seedzie mogą się przesunąć (2,05 vs 2,15 itd.).
- Rozkład danych jest sztuczny (reguły próbkowania), więc liczebności klas nie odzwierciedlają rzeczywistości.
- Luki (< 0,5 h) nie są reprezentowane — drzewo nie potrafi powiedzieć „nie wiem”.
- Wynik na teście nie jest podany celowo (test zamknięty do Z6); wszystkie liczby są z treningu i CV na treningu.

## Opcjonalnie: szum etykiet

`python ml/generator.py --szum 0.10` zmienia 10% etykiet na inną klasę (zapisane w `metadane.json`); czysta etykieta zostaje
w kolumnie `zajecie_czyste` (nie trafia do X). Potem `podzial.py` i `trening.py` jak zwykle — trening raportuje osobno
trafność względem etykiet zaszumionych i zgodność z czystą bazą. Przykładowo (seed 42): drzewo `max_depth=4` ma CV 0,847
względem etykiet zaszumionych, ale 0,958 zgodności z czystymi; drzewo bez limitu dopasowuje szum (150 liści, CV 0,793 / 0,901).
Domyślne pliki w `ml/` są wygenerowane **bez szumu**.

---

## Z5: Metryki wielu klas, walidacja krzyżowa i dobór parametrów drzewa

**Autor:** Mateusz Groszewski · Inżynieria wiedzy i maszynowe uczenie, spotkanie 5, zadanie Z5

Dziedzina i dane bez zmian z Z4: „Co zrobić w wolnym czasie?”, `ml/dane.csv` (879 wierszy, 17 klas),
podział z `ml/podzial.json` (trening 703 / test 176). **Test jest zamknięty do Z6**: `strojenie.py` czyta tylko `test_sample_ids`, żeby go odłożyć.

### Zawartość

| Plik | Co zawiera |
|---|---|
| `ml/strojenie.py` | GridSearchCV (21 ustawień) + StratifiedGroupKFold, raport klas i macierz z predykcji out-of-fold, wykres głębokości, ROC, zamrożenie modelu |
| `ml/wyniki_cv.csv` | każde ustawienie: macro-F1 trening, CV średnia ± odch., liście, rzeczywista głębokość, ranking, wybrany |
| `ml/raport_klas.csv`, `ml/macierz_pomylek.csv` | precision / recall / F1 / support klas i macierz pomyłek (out-of-fold, wiersze = prawda) |
| `ml/glebokosc.png` | macro-F1 trening i CV względem `max_depth` (`min_samples_leaf = 1`) |
| `ml/roc.png` | ROC one-vs-rest dla klasy „piknik w parku” (out-of-fold) |
| `ml/model.joblib` | zamrożony Pipeline (OneHotEncoder + DecisionTreeClassifier) dopasowany na całym treningu |
| `ml/model_info.json` | parametry, metryka wyboru i wynik CV, lista klas, opis walidacji i ROC, wersje bibliotek |
| `ml/szum_10/` | eksperyment kontrolny z 10% szumu etykiet treningu (bez zamrażania modelu) |

### Jak uruchomić Z5 (z katalogu głównego repozytorium)

```
pip install -r requirements.txt
python ml/strojenie.py                 # główne wyniki
python ml/strojenie.py --szum 0.10     # opcjonalnie: eksperyment kontrolny → ml/szum_10/
```

Deterministyczne (`random_state = 42`); wyniki policzone na scikit-learn 1.9.1.

### Walidacja

- `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` tylko na treningu (703 wiersze, 441 grup);
  grupa = identyczna kombinacja wejść, więc duplikaty nie trafiają do różnych foldów.
- Kodowanie w Pipeline → dopasowane osobno w każdym foldzie.
- Metryka wyboru ustalona przed strojeniem: **macro-F1** (`scoring="f1_macro"`).
- Siatka: `max_depth ∈ {2, 3, 4, 5, 6, 8, None}` × `min_samples_leaf ∈ {1, 5, 10}`.
- Remis (różnica ≤ 0,001) → prostsze drzewo: mniej liści, mniejsza głębokość, niższy limit, większe `min_samples_leaf`.

| max_depth | min_samples_leaf | macro-F1 trening | macro-F1 CV |
|---|---|---|---|
| 2 | 1 | 0,113 | 0,113 ± 0,002 |
| 3 | 1 | 0,347 | 0,345 ± 0,004 |
| 4 | 1 | 0,860 | 0,855 ± 0,009 |
| 5–bez limitu | 1 / 5 / 10 | 1,000 | 0,993 ± 0,013 |

### Wybrany model i uzasadnienie

**`max_depth = 5`, `min_samples_leaf = 10`** (głębokość 5, 17 liści), macro-F1 CV **0,993 ± 0,013**.

- 12 ustawień (`max_depth ≥ 5`) buduje to samo drzewo i remisuje; zgodnie z regułą remisu wybrano najprostszy opis
  (najniższy limit głębokości, największe `min_samples_leaf`).
- Głębokość 5 to minimum: przy 4 klasy „mecz ze znajomymi” i „piknik w parku” nie mają liścia (CV 0,855).
- Jawne limity nic nie kosztują na czystych danych, a przy 10% szumie to samo ustawienie wygrywa
  (CV 0,888 wobec 0,853 dla drzewa bez limitów, które ma 120 liści i trening 0,950), więc chronią przed przeuczeniem.

Lista klas (kolejność `model.classes_`): bieganie, długi spacer, gra w koszykówkę, gry na konsoli, kawa na mieście, kino,
krótki spacer, kręgle, książka, mecz ze znajomymi, piknik w parku, planszówki, serial, siłownia, trening w domu,
wycieczka rowerowa, wyjazd za miasto.

### Raport klas (out-of-fold)

macro-F1 **0,993**, balanced accuracy **0,995**, accuracy 0,994. Najsłabsza klasa: piknik w parku (F1 0,941, precision 0,889).
Jedyne pomyłki: wyjazd za miasto → piknik w parku ×2 (wejście 8,5 h, tuż nad progiem 8 h z R7) i kino → planszówki ×2
(2,1 h, tuż nad progiem 2 h z R3/R4). Gdy taka grupa jest w walidacji, w treningu foldu brakuje przykładów blisko progu,
więc drzewo stawia próg w środku luki.

ROC (OvR) dla „piknik w parku”: support 16, CV out-of-fold na treningu, **AUC = 0,999**
(jeden schodek, bo czyste liście dają tylko prawdopodobieństwa 0/1).

### Ograniczenia

- Etykiety pochodzą z silnika: wynik mierzy zgodność z regułami, nie jakość porad.
- Dane są bez szumu i deterministyczne, więc na czystych danych nie widać przeuczenia (stąd eksperyment z szumem).
- Wynik na teście nie jest podany celowo (Z6).

**Bezpieczeństwo:** `model.joblib` wczytuj tylko z własnego repozytorium (pickle może wykonać kod przy wczytaniu).
