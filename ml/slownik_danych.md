# Słownik danych: ml/dane.csv

Dziedzina: Co zrobić w wolnym czasie? — doradca spędzania wolnego czasu. Jeden wiersz = jeden przypadek (losowe wejścia + decyzja silnika).

| Kolumna | Typ | Dziedzina | Rola | Opis |
|---|---|---|---|---|
| `sample_id` | int | 0…N−1 | techniczna (nie X) | numer losowania; luki mają brakujące numery |
| `pogoda` | kategoria | ładna / brzydka | **cecha X** | Jaka jest pogoda? |
| `wolny_czas` | float | 0–24, krok 0.1 | **cecha X** | Ile masz wolnego czasu (w godzinach)? |
| `towarzystwo` | kategoria | sam / ze znajomymi | **cecha X** | Spędzasz czas sam czy ze znajomymi? |
| `energia` | kategoria | dużo / mało | **cecha X** | Ile masz energii? |
| `zajecie` | kategoria | 17 klas | **etykieta y** | decyzja silnika |
| `regula_decyzji` | tekst | R7–R23 | techniczna (nie X) | reguła, która ustaliła decyzję (przeciek!) |
| `label_source` | tekst | rule_engine / rule_engine+noise | techniczna (nie X) | źródło etykiety |

Nie trafiają do X: wnioski pośrednie silnika (`miejsce`, `dlugosc`, `tryb`) — powstają z decyzji/wnioskowania, więc byłyby przeciekiem; kolumny techniczne i etykieta.
