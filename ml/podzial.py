"""Z4, krok 2: podział trening/test bez przecieku → ml/podzial.json.

- warstwowo: udziały klas podobne w obu częściach,
- grupy powtórzeń: identyczna kombinacja wejść zawsze w jednej części,
- StratifiedGroupKFold(5), jeden fold (ok. 20%) to test — ZAMKNIĘTY do Z6,
- random_state zapisany w pliku.

Uruchom z katalogu lab4/:  python ml/podzial.py
"""
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

KATALOG = Path(__file__).resolve().parent
RANDOM_STATE = 42
N_FOLDOW = 5


def grupy_wejsc(df, cechy):
    """Numer grupy = identyczna kombinacja wartości cech X."""
    return df.groupby(cechy, sort=False).ngroup()


def main():
    meta = json.loads((KATALOG / "metadane.json").read_text(encoding="utf-8"))
    df = pd.read_csv(KATALOG / "dane.csv")
    cechy, y = meta["cechy_X"], meta["etykieta"]
    grupy = grupy_wejsc(df, cechy)

    sgkf = StratifiedGroupKFold(n_splits=N_FOLDOW, shuffle=True, random_state=RANDOM_STATE)
    idx_tren, idx_test = next(sgkf.split(df[cechy], df[y], groups=grupy))
    tren, test = df.iloc[idx_tren], df.iloc[idx_test]

    # Kontrole: brak wspólnych grup, każda klasa w obu częściach.
    wspolne = set(grupy.iloc[idx_tren]) & set(grupy.iloc[idx_test])
    assert not wspolne, f"te same wejścia w treningu i teście: {len(wspolne)} grup"
    klasy = sorted(df[y].unique())
    brak_tren = [k for k in klasy if k not in set(tren[y])]
    brak_test = [k for k in klasy if k not in set(test[y])]

    tabela = pd.DataFrame({
        "trening": tren[y].value_counts(),
        "test": test[y].value_counts(),
    }).fillna(0).astype(int).sort_values("trening", ascending=False)
    tabela["udzial_tren_%"] = (100 * tabela["trening"] / len(tren)).round(1)
    tabela["udzial_test_%"] = (100 * tabela["test"] / len(test)).round(1)

    wynik = {
        "metoda": f"StratifiedGroupKFold(n_splits={N_FOLDOW}, shuffle=True), fold 0 = test",
        "random_state": RANDOM_STATE,
        "grupa": "identyczna kombinacja wejść: " + ", ".join(cechy),
        "n_trening": len(tren),
        "n_test": len(test),
        "n_grup_trening": int(grupy.iloc[idx_tren].nunique()),
        "n_grup_test": int(grupy.iloc[idx_test].nunique()),
        "klasy_brak_w_treningu": brak_tren,
        "klasy_brak_w_tescie": brak_test,
        "liczebnosci_klas": tabela[["trening", "test"]].to_dict(orient="index"),
        "test_sample_ids": sorted(int(i) for i in test["sample_id"]),
        "uwaga": "test zamknięty do Z6: trening.py go nie używa",
    }
    (KATALOG / "podzial.json").write_text(json.dumps(wynik, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Trening: {len(tren)} wierszy ({wynik['n_grup_trening']} grup), "
          f"test: {len(test)} wierszy ({wynik['n_grup_test']} grup); wspólnych grup: 0")
    print(tabela.to_string())
    if brak_tren or brak_test:
        print("UWAGA: klasy niereprezentowane — trening:", brak_tren, "test:", brak_test)
    else:
        print("Wszystkie klasy są w treningu i w teście.")
    print("Zapisano ml/podzial.json")


if __name__ == "__main__":
    main()
