"""Weryfikacja bazy wiedzy (odpowiednik programu Cake z pakietu SPHINX) — spotkanie 3.
Uruchom: python se/weryfikacja.py wiedza/kawa_z_bledami.json
"""
import sys
from pathlib import Path

from silnik import OPERATORY, wczytaj_baze


def weryfikuj(baza):
    """Zwraca listę (poziom, komunikat); poziom to 'BŁĄD' albo 'UWAGA'."""
    raport = []
    atrybuty = baza["atrybuty"]
    reguly = baza["reguly"]

    # Test 1 (gotowy): powtórzone identyfikatory reguł
    ids = [r["id"] for r in reguly]
    for id_ in sorted({i for i in ids if ids.count(i) > 1}):
        raport.append(("BŁĄD", f"Powtórzony identyfikator reguły {id_}"))

    # Test 2 (gotowy): niezadeklarowane atrybuty i nieznane operatory w warunkach
    for r in reguly:
        for atr, op, wart in r["jesli"]:
            if atr not in atrybuty:
                raport.append(("BŁĄD", f"{r['id']}: niezadeklarowany atrybut '{atr}'"))
            if op not in OPERATORY:
                raport.append(("BŁĄD", f"{r['id']}: nieznany operator '{op}'"))

    # TODO 3: wartości spoza dziedziny — dla atrybutów z listą "wartosci"
    #         sprawdź warunki z operatorem == lub != (BŁĄD).
    for r in reguly:
        for atr, op, wart in r["jesli"]:
            opis = atrybuty.get(atr)
            if opis and "wartosci" in opis and op in ("==", "!=") and wart not in opis["wartosci"]:
                raport.append(("BŁĄD", f"{r['id']}: wartość {wart!r} spoza dziedziny {atr!r}"))

    # TODO 4: nieużywane atrybuty wejściowe (typ inny niż "wniosek", nieobecne w żadnym warunku)
    #         oraz nieużywane wartości atrybutów typu "wybor" (UWAGA).
    uzyte_atrybuty = {atr for r in reguly for atr, _, _ in r["jesli"]}
    # Wartość jest używana, gdy warunek ją wskazuje (==) albo ją dopuszcza (atr != inna_wartość),
    # np. pora_dnia != 'wieczór' obejmuje 'rano' i 'popołudnie' — inaczej byłby fałszywy alarm.
    uzyte_wartosci = set()
    for r in reguly:
        for atr, op, wart in r["jesli"]:
            if op == "==":
                uzyte_wartosci.add((atr, wart))
            elif op == "!=":
                for inna in atrybuty.get(atr, {}).get("wartosci", []):
                    if inna != wart:
                        uzyte_wartosci.add((atr, inna))
    for nazwa, opis in atrybuty.items():
        if opis["typ"] == "wniosek":
            continue
        if nazwa not in uzyte_atrybuty:
            raport.append(("UWAGA", f"Atrybut {nazwa!r} nie jest używany w żadnej regule"))
        elif opis["typ"] == "wybor":
            for wart in opis.get("wartosci", []):
                if (nazwa, wart) not in uzyte_wartosci:
                    raport.append(("UWAGA", f"Wartość {wart!r} atrybutu {nazwa!r} nieużywana"))

    # TODO 5: warunek niemożliwy do spełnienia — warunek atr == wart, gdzie atr jest typu "wniosek",
    #         a żadna reguła nie ma wniosku ["atr", "wart"] (BŁĄD).
    wytwarzane = {tuple(r["to"]) for r in reguly}
    for r in reguly:
        for atr, op, wart in r["jesli"]:
            if (op == "==" and atrybuty.get(atr, {}).get("typ") == "wniosek"
                    and (atr, wart) not in wytwarzane):
                raport.append(("BŁĄD", f"{r['id']}: warunek {atr} == {wart!r} nigdy niespełniony"))

    # TODO 6: porównaj każdą parę reguł (warunki zamień na zbiory krotek: {tuple(w) for w in r["jesli"]}):
    #   - te same warunki i ten sam wniosek       -> duplikat (UWAGA)
    #   - te same warunki, inna wartość wniosku   -> sprzeczność (BŁĄD)
    #   - ten sam wniosek, warunki A ⊂ warunki B  -> B jest pochłaniana przez A (UWAGA)
    for i, a in enumerate(reguly):
        for b in reguly[i + 1:]:
            wa = {tuple(w) for w in a["jesli"]}
            wb = {tuple(w) for w in b["jesli"]}
            if wa == wb:
                if a["to"] == b["to"]:
                    raport.append(("UWAGA", f"{a['id']} i {b['id']} są identyczne (duplikat)"))
                elif a["to"][0] == b["to"][0]:
                    raport.append(("BŁĄD", f"{a['id']} i {b['id']} są sprzeczne: te same warunki"))
            elif a["to"] == b["to"]:
                if wa < wb:
                    raport.append(("UWAGA", f"{b['id']} jest pochłaniana przez {a['id']} (zbędna)"))
                elif wb < wa:
                    raport.append(("UWAGA", f"{a['id']} jest pochłaniana przez {b['id']} (zbędna)"))

    # TODO 7: cel główny baza["cel"] musi być wnioskiem co najmniej jednej reguły (BŁĄD).
    if not any(r["to"][0] == baza["cel"] for r in reguly):
        raport.append(("BŁĄD", f"Cel {baza['cel']!r} nieosiągalny: żadna reguła go nie ustala"))

    return raport


if __name__ == "__main__":
    plik = sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent.parent / "wiedza" / "kawa.json"
    wyniki = weryfikuj(wczytaj_baze(plik))
    if not wyniki:
        print("Baza wiedzy nie zawiera wykrytych problemów.")
    for poziom, komunikat in wyniki:
        print(f"[{poziom}] {komunikat}")
    print(f"\nZnaleziono: {len(wyniki)} (w kawa_z_bledami.json jest 10 problemów do wykrycia)")
