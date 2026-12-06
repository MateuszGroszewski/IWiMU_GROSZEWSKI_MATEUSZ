"""Z4, krok 1: generator danych z własnego silnika (baza z Z2–Z3: „Co zrobić w wolnym czasie?”).

Losuje wejścia z zadeklarowanych domen, silnik (wnioskowanie w przód) ustala decyzję.
Brak decyzji → raport luk ml/luki.json. Wynik: ml/dane.csv, ml/metadane.json, ml/slownik_danych.md.

Uruchom z katalogu lab4/:
    python ml/generator.py                 # 1000 wierszy, bez szumu
    python ml/generator.py --szum 0.10     # opcjonalnie: 10% etykiet zmienionych na inną klasę
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

KATALOG = Path(__file__).resolve().parent
sys.path.insert(0, str(KATALOG.parent / "se"))
from silnik import wczytaj_baze, wnioskuj_w_przod  # noqa: E402

BAZA = KATALOG.parent / "wiedza" / "moja_dziedzina.json"
SEED = 42
N = 1000

# Reguły próbkowania (zapisywane w metadanych).
# wolny_czas: siatka co 0,1 h. Połowa losowań z [0; 2) h, połowa z [2; 24] h.
# Bez tego „krótko” (0,5–2 h) to tylko ~6% zakresu 0–24 h i 8 klas „krótkich” miałoby po kilka przykładów.
KROK_LICZB = {"wolny_czas": 0.1}
MIESZANKA = {"wolny_czas": [{"zakres": [0, 1.9], "udzial": 0.5}, {"zakres": [2, 24], "udzial": 0.5}]}


def losuj_liczbe(rng, nazwa, opis):
    krok = KROK_LICZB.get(nazwa, 1)
    przedzialy = MIESZANKA.get(nazwa, [{"zakres": opis["zakres"], "udzial": 1.0}])
    p = [przedzial["udzial"] for przedzial in przedzialy]
    lo, hi = przedzialy[rng.choice(len(przedzialy), p=p)]["zakres"]
    kroki = int(round((hi - lo) / krok))
    wartosc = lo + krok * int(rng.integers(0, kroki + 1))
    return int(wartosc) if krok == 1 else round(wartosc, 1)


def generuj(baza, n, seed, szum):
    A = baza["atrybuty"]
    cel = baza["cel"]
    wejscia = [a for a, opis in A.items() if opis["typ"] != "wniosek"]
    klasy = A[cel]["wartosci"]
    rng = np.random.default_rng(seed)

    wiersze, luki = [], []
    for i in range(n):
        x = {}
        for nazwa in wejscia:
            if A[nazwa]["typ"] == "liczba":
                x[nazwa] = losuj_liczbe(rng, nazwa, A[nazwa])
            else:
                x[nazwa] = str(rng.choice(A[nazwa]["wartosci"]))
        fakty, slad = wnioskuj_w_przod(baza, x)
        if fakty.get(cel) is None:
            luki.append({"sample_id": i, **x, "slad": slad})
            continue
        etykieta = fakty[cel]
        wiersz = {"sample_id": i, **x}
        if szum > 0:
            wiersz[f"{cel}_czyste"] = etykieta
            if rng.random() < szum:  # szum zawsze zmienia etykietę na INNĄ klasę
                etykieta = str(rng.choice([k for k in klasy if k != etykieta]))
        wiersz[cel] = etykieta
        wiersz["regula_decyzji"] = slad[-1]  # kolumna techniczna: NIE trafia do X
        wiersz["label_source"] = "rule_engine" if etykieta == fakty[cel] else "rule_engine+noise"
        wiersze.append(wiersz)
    return pd.DataFrame(wiersze), luki, wejscia


def zapisz_slownik(sciezka, baza, wejscia, szum):
    A, cel = baza["atrybuty"], baza["cel"]
    linie = [
        "# Słownik danych: ml/dane.csv", "",
        f"Dziedzina: {baza['nazwa']}. Jeden wiersz = jeden przypadek (losowe wejścia + decyzja silnika).", "",
        "| Kolumna | Typ | Dziedzina | Rola | Opis |",
        "|---|---|---|---|---|",
        "| `sample_id` | int | 0…N−1 | techniczna (nie X) | numer losowania; luki mają brakujące numery |",
    ]
    for a in wejscia:
        opis = A[a]
        if opis["typ"] == "liczba":
            dz = f"{opis['zakres'][0]}–{opis['zakres'][1]}, krok {KROK_LICZB.get(a, 1)}"
            typ = "float" if KROK_LICZB.get(a, 1) != 1 else "int"
        else:
            dz, typ = " / ".join(opis["wartosci"]), "kategoria"
        linie.append(f"| `{a}` | {typ} | {dz} | **cecha X** | {opis.get('pytanie', '')} |")
    if szum > 0:
        linie.append(f"| `{cel}_czyste` | kategoria | {len(A[cel]['wartosci'])} klas | techniczna (nie X) "
                     "| etykieta silnika przed szumem |")
    linie += [
        f"| `{cel}` | kategoria | {len(A[cel]['wartosci'])} klas | **etykieta y** | decyzja silnika"
        + (f" (z szumem {szum:.0%})" if szum > 0 else "") + " |",
        "| `regula_decyzji` | tekst | R7–R23 | techniczna (nie X) | reguła, która ustaliła decyzję (przeciek!) |",
        "| `label_source` | tekst | rule_engine / rule_engine+noise | techniczna (nie X) | źródło etykiety |",
        "",
        "Nie trafiają do X: wnioski pośrednie silnika ("
        + ", ".join(f"`{a}`" for a, o in A.items() if o["typ"] == "wniosek" and a != cel)
        + ") — powstają z decyzji/wnioskowania, więc byłyby przeciekiem; kolumny techniczne i etykieta.",
        "",
    ]
    sciezka.write_text("\n".join(linie), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-n", type=int, default=N)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--szum", type=float, default=0.0, help="udział etykiet zmienionych na inną klasę")
    args = parser.parse_args()

    baza = wczytaj_baze(BAZA)
    cel = baza["cel"]
    df, luki, wejscia = generuj(baza, args.n, args.seed, args.szum)

    df.to_csv(KATALOG / "dane.csv", index=False)
    (KATALOG / "luki.json").write_text(json.dumps({
        "opis": "wejścia, dla których silnik nie ustalił decyzji (brak reguły)",
        "liczba": len(luki),
        "przyklady": luki,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    liczebnosci = Counter(df[cel])
    brakujace = [k for k in baza["atrybuty"][cel]["wartosci"] if k not in liczebnosci]
    grupy = df.groupby(wejscia).ngroups
    meta = {
        "baza": str(BAZA.relative_to(KATALOG.parent)),
        "seed": args.seed,
        "n_losowan": args.n,
        "n_wierszy": len(df),
        "n_luk": len(luki),
        "n_unikalnych_wejsc": grupy,
        "szum": args.szum,
        "reguly_probkowania": {
            "symboliczne": "równomiernie z listy wartości",
            "krok_liczb": KROK_LICZB,
            "mieszanka": MIESZANKA,
        },
        "cechy_X": wejscia,
        "cechy_symboliczne": [a for a in wejscia if baza["atrybuty"][a]["typ"] != "liczba"],
        "cechy_liczbowe": [a for a in wejscia if baza["atrybuty"][a]["typ"] == "liczba"],
        "etykieta": cel,
        "etykieta_czysta": f"{cel}_czyste" if args.szum > 0 else cel,
        "kolumny_techniczne": ["sample_id", "regula_decyzji", "label_source"]
        + ([f"{cel}_czyste"] if args.szum > 0 else []),
        "liczebnosci_klas": dict(liczebnosci.most_common()),
        "klasy_bez_przykladow": brakujace,
    }
    (KATALOG / "metadane.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    zapisz_slownik(KATALOG / "slownik_danych.md", baza, wejscia, args.szum)

    print(f"Zapisano ml/dane.csv: {len(df)} wierszy, {grupy} unikalnych wejść, {len(liczebnosci)} klas")
    print(f"Luki (brak decyzji): {len(luki)} → ml/luki.json")
    unikalne = df.drop_duplicates(wejscia + [cel]).groupby(cel).size()
    print("Klasa: wiersze / unikalne wejścia")
    for k, c in liczebnosci.most_common():
        znak = "" if unikalne[k] >= 10 else "   ← mniej niż 10 niezależnych przypadków"
        print(f"  {k:<20} {c:>4} / {unikalne[k]:>4}{znak}")
    if brakujace:
        print("UWAGA: klasy bez przykładów:", brakujace)


if __name__ == "__main__":
    main()
