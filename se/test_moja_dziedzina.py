"""Testy własnej bazy wiedzy (Z2). Uruchom: python se/test_moja_dziedzina.py

Każdy przypadek sprawdza oba tryby: w przód (wszystkie dane od razu) i wstecz (system sam pyta).
Oba tryby muszą dać oczekiwany wynik, a w trybie wstecz system nie może zapytać dwa razy o to samo.
"""
import copy
from pathlib import Path

from silnik import wczytaj_baze, wnioskuj_w_przod, wnioskuj_wstecz

baza = wczytaj_baze(Path(__file__).parent.parent / "wiedza" / "moja_dziedzina.json")
CEL = baza["cel"]

# (nr, rodzaj, dane wejściowe, oczekiwana decyzja, oczekiwany ślad w przód albo None)
PRZYPADKI = [
    ("T1", "typowy",
     {"pogoda": "ładna", "wolny_czas": 3, "towarzystwo": "sam", "energia": "dużo"},
     "wycieczka rowerowa", ["R1", "R3", "R5", "R8"]),
    ("T2", "typowy",
     {"pogoda": "brzydka", "wolny_czas": 1, "towarzystwo": "ze znajomymi", "energia": "mało"},
     "planszówki", ["R2", "R4", "R6", "R23"]),
    ("T3", "granica: wolny_czas = 2 (próg R3, >= 2 to już 'długo')",
     {"pogoda": "ładna", "wolny_czas": 2, "towarzystwo": "ze znajomymi", "energia": "mało"},
     "piknik w parku", None),
    ("T4", "granica: wolny_czas = 1.99 (tuż pod progiem, 'krótko')",
     {"pogoda": "ładna", "wolny_czas": 1.99, "towarzystwo": "ze znajomymi", "energia": "mało"},
     "kawa na mieście", None),
    ("T5", "granica: wolny_czas = 0.5 (dolny próg R4)",
     {"pogoda": "brzydka", "wolny_czas": 0.5, "towarzystwo": "sam", "energia": "mało"},
     "książka", None),
    ("T6", "brak wyniku: wolny_czas < 0.5 (żadna reguła nie ustala 'dlugosc')",
     {"pogoda": "brzydka", "wolny_czas": 0.25, "towarzystwo": "sam", "energia": "mało"},
     None, ["R2", "R6"]),
    ("T7", "konflikt: R7 (wyjazd) i R10 (mecz) pasują, wygrywa R7, bo stoi wyżej",
     {"pogoda": "ładna", "wolny_czas": 10, "towarzystwo": "ze znajomymi", "energia": "dużo"},
     "wyjazd za miasto", ["R1", "R3", "R5", "R7"]),
    ("T8", "granica konfliktu: wolny_czas = 8 (próg R7), konkuruje z R11 (piknik)",
     {"pogoda": "ładna", "wolny_czas": 8, "towarzystwo": "ze znajomymi", "energia": "mało"},
     "wyjazd za miasto", None),
]


def sprawdz(baza, wejscie, oczekiwane, oczekiwany_slad):
    fakty, slad = wnioskuj_w_przod(baza, wejscie)
    w_przod = fakty.get(CEL)
    w_przod_ok = w_przod == oczekiwane and (oczekiwany_slad is None or slad == oczekiwany_slad)

    zadane = []
    def zapytaj(atrybut, powod):
        zadane.append(atrybut)
        return wejscie[atrybut]
    wstecz = wnioskuj_wstecz(baza, CEL, {}, zapytaj, [])
    wstecz_ok = wstecz == oczekiwane and len(zadane) == len(set(zadane))
    return w_przod_ok and wstecz_ok, w_przod, wstecz, zadane, slad


ok = 0
for nr, rodzaj, wejscie, oczekiwane, oczekiwany_slad in PRZYPADKI:
    zaliczony, w_przod, wstecz, zadane, slad = sprawdz(baza, wejscie, oczekiwane, oczekiwany_slad)
    ok += zaliczony
    print(f"[{'OK ' if zaliczony else 'BŁĄD'}] {nr} {rodzaj}")
    print(f"       {wejscie}")
    print(f"       oczekiwane: {oczekiwane} | w przód: {w_przod} ({' -> '.join(slad)}) | "
          f"wstecz: {wstecz}, pytań: {len(zadane)}")

# Dodatkowy dowód, że o konflikcie decyduje kolejność: po przeniesieniu R7 na koniec listy
# te same dane z T7 dają mecz (R10), a nie wyjazd.
przestawiona = copy.deepcopy(baza)
r7 = next(r for r in przestawiona["reguly"] if r["id"] == "R7")
przestawiona["reguly"].remove(r7)
przestawiona["reguly"].append(r7)
wejscie_t7 = PRZYPADKI[6][2]
zaliczony, w_przod, wstecz, _, _ = sprawdz(przestawiona, wejscie_t7, "mecz ze znajomymi", None)
ok += zaliczony
print(f"[{'OK ' if zaliczony else 'BŁĄD'}] T9 konflikt po przeniesieniu R7 na koniec: "
      f"w przód: {w_przod}, wstecz: {wstecz}")

print(f"\nZaliczone przypadki: {ok}/{len(PRZYPADKI) + 1}")
