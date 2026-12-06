"""Z4, krok 3: Pipeline (one-hot + drzewo), export_text i rysunek drzewa. TYLKO na treningu.

Test z ml/podzial.json jest odkładany i nie jest tu oceniany (zamknięty do Z6).

Uruchom z katalogu lab4/:
    python ml/trening.py                  # max_depth=4 (jak na slajdach) + drzewo bez limitu głębokości
    python ml/trening.py --max-depth 6
    python ml/trening.py --criterion entropy
Wyniki: ml/drzewo_reguly.txt, ml/drzewo.png, ml/drzewo_pelne_reguly.txt, ml/drzewo_pelne.png, ml/wyniki_treningu.json
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.metrics import accuracy_score  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder  # noqa: E402
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree  # noqa: E402

KATALOG = Path(__file__).resolve().parent
RANDOM_STATE = 42


def zbuduj_model(symb, max_depth, criterion):
    kod = ColumnTransformer(
        [("sym", OneHotEncoder(handle_unknown="ignore"), symb)],
        remainder="passthrough",          # liczby bez zmian: drzewo samo znajduje próg
        verbose_feature_names_out=False)  # nazwy cech: pogoda_ładna zamiast sym__pogoda_ładna
    return Pipeline([
        ("kod", kod),
        ("drzewo", DecisionTreeClassifier(max_depth=max_depth, criterion=criterion,
                                          random_state=RANDOM_STATE)),
    ])


def progi_drzewa(model):
    """Progi podziałów znalezione przez drzewo, pogrupowane po cechach."""
    drzewo = model.named_steps["drzewo"].tree_
    nazwy = model.named_steps["kod"].get_feature_names_out()
    progi = defaultdict(set)
    for f, t in zip(drzewo.feature, drzewo.threshold):
        if f >= 0:  # -2 = liść
            progi[nazwy[f]].add(round(float(t), 2))
    return {k: sorted(v) for k, v in sorted(progi.items())}


def ucz_i_opisz(nazwa, X, y, grupy, symb, max_depth, criterion, y_czyste=None):
    model = zbuduj_model(symb, max_depth, criterion)
    model.fit(X, y)  # tylko trening!

    # Walidacja krzyżowa NA TRENINGU (grupy powtórzeń razem) — test zostaje zamknięty.
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    y_cv = cross_val_predict(zbuduj_model(symb, max_depth, criterion), X, y, cv=cv, groups=grupy)

    drzewo = model.named_steps["drzewo"]
    nazwy_cech = list(model.named_steps["kod"].get_feature_names_out())
    reguly = export_text(drzewo, feature_names=nazwy_cech, show_weights=False)
    (KATALOG / f"{nazwa}_reguly.txt").write_text(reguly, encoding="utf-8")

    szer = max(14, 2.2 * drzewo.get_n_leaves())
    fig, ax = plt.subplots(figsize=(min(szer, 60), 3 + 2.2 * drzewo.get_depth()))
    plot_tree(drzewo, feature_names=nazwy_cech, class_names=list(drzewo.classes_),
              filled=True, impurity=False, proportion=False, fontsize=7, ax=ax)
    ax.set_title(f"{nazwa}: max_depth={max_depth}, criterion={criterion}")
    fig.tight_layout()
    fig.savefig(KATALOG / f"{nazwa}.png", dpi=130)
    plt.close(fig)

    przewidziane = set(drzewo.classes_[i] for i in drzewo.tree_.value.argmax(axis=2).ravel()[
        drzewo.tree_.feature < 0])
    wynik = {
        "max_depth": max_depth,
        "criterion": criterion,
        "glebokosc": int(drzewo.get_depth()),
        "liscie": int(drzewo.get_n_leaves()),
        "trafnosc_trening": round(accuracy_score(y, model.predict(X)), 4),
        "trafnosc_cv_trening": round(accuracy_score(y, y_cv), 4),
        "klasy_bez_liscia": sorted(set(drzewo.classes_) - przewidziane),
        "progi": progi_drzewa(model),
    }
    if y_czyste is not None:
        wynik["zgodnosc_cv_z_czystymi_etykietami"] = round(accuracy_score(y_czyste, y_cv), 4)

    pomylki = pd.crosstab(pd.Series(y.values, name="silnik"), pd.Series(y_cv, name="drzewo (CV)"))
    pary = [(a, b, int(pomylki.loc[a, b])) for a in pomylki.index for b in pomylki.columns
            if a != b and pomylki.loc[a, b] > 0]
    wynik["najczestsze_pomylki_cv"] = [
        {"silnik": a, "drzewo": b, "ile": n} for a, b, n in sorted(pary, key=lambda p: -p[2])[:8]]
    return wynik, reguly


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-depth", type=int, default=4)
    parser.add_argument("--criterion", choices=["gini", "entropy"], default="gini")
    args = parser.parse_args()

    meta = json.loads((KATALOG / "metadane.json").read_text(encoding="utf-8"))
    podzial = json.loads((KATALOG / "podzial.json").read_text(encoding="utf-8"))
    df = pd.read_csv(KATALOG / "dane.csv")

    cechy, symb, y_kol = meta["cechy_X"], meta["cechy_symboliczne"], meta["etykieta"]
    test_ids = set(podzial["test_sample_ids"])
    tren = df[~df["sample_id"].isin(test_ids)].reset_index(drop=True)  # test odłożony
    X, y = tren[cechy], tren[y_kol]      # X: tylko dane dostępne przy decyzji
    grupy = tren.groupby(cechy, sort=False).ngroup()
    y_czyste = tren[meta["etykieta_czysta"]] if meta["etykieta_czysta"] != y_kol else None

    print(f"Trening: {len(tren)} wierszy, cechy X = {cechy}, y = {y_kol}; test ({len(test_ids)}) odłożony do Z6")
    wyniki = {}
    for nazwa, glebokosc in [("drzewo", args.max_depth), ("drzewo_pelne", None)]:
        wynik, reguly = ucz_i_opisz(nazwa, X, y, grupy, symb, glebokosc, args.criterion, y_czyste)
        wyniki[nazwa] = wynik
        print(f"\n=== {nazwa} (max_depth={glebokosc}) ===")
        print(f"głębokość {wynik['glebokosc']}, liście {wynik['liscie']}, "
              f"trafność na treningu {wynik['trafnosc_trening']:.3f}, CV na treningu {wynik['trafnosc_cv_trening']:.3f}")
        if "zgodnosc_cv_z_czystymi_etykietami" in wynik:
            print(f"zgodność CV z czystymi etykietami silnika: {wynik['zgodnosc_cv_z_czystymi_etykietami']:.3f}")
        print("progi znalezione przez drzewo:", wynik["progi"])
        if wynik["klasy_bez_liscia"]:
            print("klasy bez własnego liścia:", wynik["klasy_bez_liscia"])
        print("najczęstsze pomyłki (CV):",
              ", ".join(f"{p['silnik']}→{p['drzewo']} ×{p['ile']}" for p in wynik["najczestsze_pomylki_cv"]) or "brak")
        print(f"reguły drzewa: ml/{nazwa}_reguly.txt, rysunek: ml/{nazwa}.png")
        if nazwa == "drzewo":
            print(reguly)

    (KATALOG / "wyniki_treningu.json").write_text(json.dumps(wyniki, ensure_ascii=False, indent=2),
                                                   encoding="utf-8")
    print("Zapisano ml/wyniki_treningu.json")


if __name__ == "__main__":
    main()
