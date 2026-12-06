"""Karta pracy, zad. 1–2: entropia, indeks Giniego i zysk informacyjny.

Uruchom z katalogu lab4/:  python ml/entropia.py
Na końcu liczy zysk informacyjny każdej cechy wejściowej na ml/dane.csv (jeśli plik już istnieje),
czyli to, co drzewo „widzi” przy wyborze pierwszego pytania (korzenia).
"""
from math import log2
from pathlib import Path


def entropia(*liczebnosci):
    """H = −Σ pᵢ log₂ pᵢ, np. entropia(9, 5) = 0.940."""
    n = sum(liczebnosci)
    return -sum(c / n * log2(c / n) for c in liczebnosci if c)


def gini(*liczebnosci):
    """G = 1 − Σ pᵢ², np. gini(2, 1) = 0.444."""
    n = sum(liczebnosci)
    return 1 - sum((c / n) ** 2 for c in liczebnosci)


def zysk(przed, galezie, miara=entropia):
    """Zysk = H(przed) − Σ (nᵢ/n)·H(gałąź i).
    przed: liczebności klas przed podziałem, np. (3, 3)
    galezie: lista liczebności w gałęziach, np. [(3, 0), (0, 3)]"""
    n = sum(przed)
    return miara(*przed) - sum(sum(g) / n * miara(*g) for g in galezie)


def _liczebnosci(seria):
    return tuple(seria.value_counts().values)


def zysk_cechy(df, cecha, y):
    """Zysk informacyjny cechy na danych. Cecha symboliczna: gałąź na każdą wartość (jak ID3).
    Cecha liczbowa: najlepszy próg binarny cecha ≤ t (jak CART). Zwraca (zysk, opis podziału)."""
    przed = _liczebnosci(df[y])
    import pandas as pd
    if not pd.api.types.is_numeric_dtype(df[cecha]):
        galezie = [_liczebnosci(g[y]) for _, g in df.groupby(cecha)]
        return zysk(przed, galezie), "gałąź na każdą wartość"
    wartosci = sorted(df[cecha].unique())
    najlepszy = (-1.0, None)
    for a, b in zip(wartosci, wartosci[1:]):
        t = (a + b) / 2
        lewa, prawa = df[df[cecha] <= t], df[df[cecha] > t]
        z = zysk(przed, [_liczebnosci(lewa[y]), _liczebnosci(prawa[y])])
        if z > najlepszy[0]:
            najlepszy = (z, t)
    return najlepszy[0], f"próg ≤ {najlepszy[1]:.2f}"


if __name__ == "__main__":
    print("Zad. 1: entropia")
    print(f"  entropia(3, 3) = {entropia(3, 3):.3f}   # 1.000")
    print(f"  entropia(2, 1) = {entropia(2, 1):.3f}   # 0.918")
    print(f"  entropia(9, 5) = {entropia(9, 5):.3f}   # 0.940 (golf)")
    print(f"  entropia(4, 0) = {entropia(4, 0):.3f}   # 0 (zbiór czysty)")
    print(f"  entropia(1,1,1,1) = {entropia(1, 1, 1, 1):.3f}   # log2(4) = 2")
    print("Gini")
    print(f"  gini(3, 3) = {gini(3, 3):.3f}   # 0.5")
    print(f"  gini(2, 1) = {gini(2, 1):.3f}   # 0.444")
    print("Zad. 2: zysk informacyjny (6 przykładów, 3A + 3B)")
    print(f"  podział 1 (3|0, 0|3): {zysk((3, 3), [(3, 0), (0, 3)]):.3f}   # 1.000")
    print(f"  podział 2 (2|1, 1|2): {zysk((3, 3), [(2, 1), (1, 2)]):.3f}   # 0.082")

    sciezka = Path(__file__).with_name("dane.csv")
    if sciezka.exists():
        import json
        import pandas as pd
        df = pd.read_csv(sciezka)
        meta = json.loads(Path(__file__).with_name("metadane.json").read_text(encoding="utf-8"))
        y = meta["etykieta"]
        print(f"\nZysk informacyjny cech na {sciezka.name} ({len(df)} wierszy, H(y) = "
              f"{entropia(*_liczebnosci(df[y])):.3f} bita):")
        wyniki = sorted(((*zysk_cechy(df, c, y), c) for c in meta["cechy_X"]), reverse=True)
        for z, opis, c in wyniki:
            print(f"  {c:<12} {z:.3f}  ({opis})")
    else:
        print("\n(ml/dane.csv jeszcze nie istnieje — uruchom najpierw python ml/generator.py)")
