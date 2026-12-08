"""Z5: dobór parametrów drzewa walidacją krzyżową NA TRENINGU, raport klas out-of-fold, ROC, zamrożenie modelu.

Test z ml/podzial.json jest tylko odkładany (po test_sample_ids) i nie jest tu w żaden sposób oceniany
(zamknięty do Z6).

Uruchom z katalogu lab5/:
    python ml/strojenie.py
    python ml/strojenie.py --klasa-roc "piknik w parku"   # ROC dla wybranej klasy (domyślnie: najsłabsza klasa OOF)

Wyniki (w ml/):
    wyniki_cv.csv      wszystkie ustawienia siatki: macro-F1 trening, CV średnia ± odch., liście, głębokość
    glebokosc.png      macro-F1 trening/CV względem max_depth (min_samples_leaf = 1)
    roc.png            krzywa ROC (one-vs-rest) dla jednej klasy, z predykcji out-of-fold
    raport_klas.csv    precision / recall / F1 / support każdej klasy (out-of-fold)
    macierz_pomylek.csv  macierz pomyłek out-of-fold (wiersze: prawda, kolumny: predykcja)
    model.joblib       zamrożony Pipeline (OneHotEncoder + DecisionTreeClassifier) dopasowany na całym treningu
    model_info.json    parametry, metryka wyboru i wynik CV, lista klas, opis walidacji i ROC
"""
import argparse
import json
from datetime import date
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.metrics import (accuracy_score, auc, balanced_accuracy_score,  # noqa: E402
                             classification_report, confusion_matrix, f1_score, roc_curve)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, cross_val_predict  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder  # noqa: E402
from sklearn.tree import DecisionTreeClassifier  # noqa: E402

KATALOG = Path(__file__).resolve().parent
RANDOM_STATE = 42
N_FOLDOW = 5
METRYKA = "f1_macro"          # metryka wyboru ustalona PRZED strojeniem
TOLERANCJA_REMISU = 0.001
WYJ = KATALOG                 # katalog wyników (przy --szum: ml/szum_XX/)     # różnica średniego macro-F1 CV traktowana jako remis → wybieramy prostszy model
SIATKA = {
    "drzewo__max_depth": [2, 3, 4, 5, 6, 8, None],
    "drzewo__min_samples_leaf": [1, 5, 10],
}


def zbuduj_model(symb):
    kod = ColumnTransformer(
        [("sym", OneHotEncoder(handle_unknown="ignore"), symb)],
        remainder="passthrough",
        verbose_feature_names_out=False)
    return Pipeline([
        ("kod", kod),  # kodowanie w Pipeline → dopasowywane osobno w każdym foldzie
        ("drzewo", DecisionTreeClassifier(random_state=RANDOM_STATE)),
    ])


def wczytaj_trening():
    meta = json.loads((KATALOG / "metadane.json").read_text(encoding="utf-8"))
    podzial = json.loads((KATALOG / "podzial.json").read_text(encoding="utf-8"))
    df = pd.read_csv(KATALOG / "dane.csv")
    cechy, symb, y_kol = meta["cechy_X"], meta["cechy_symboliczne"], meta["etykieta"]
    test_ids = set(podzial["test_sample_ids"])
    tren = df[~df["sample_id"].isin(test_ids)].reset_index(drop=True)  # test odłożony, nieużywany
    X, y = tren[cechy], tren[y_kol]
    grupy = tren.groupby(cechy, sort=False).ngroup()  # identyczne wejścia = jedna grupa
    return X, y, grupy, cechy, symb, y_kol, len(test_ids)


def zloznosc(model, X, y, params):
    m = sklearn.base.clone(model).set_params(**params).fit(X, y)
    d = m.named_steps["drzewo"]
    return int(d.get_n_leaves()), int(d.get_depth())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--klasa-roc", default=None,
                        help="klasa dodatnia dla ROC (OvR); domyślnie klasa o najniższym F1 out-of-fold")
    parser.add_argument("--szum", type=float, default=0.0,
                        help="eksperyment dodatkowy: udział etykiet TRENINGU zmienionych na inną klasę; "
                             "wyniki trafiają do ml/szum_XX/, główne pliki zostają bez zmian")
    args = parser.parse_args()

    global WYJ
    X, y, grupy, cechy, symb, y_kol, n_test = wczytaj_trening()
    y_czyste = y.copy()
    if args.szum > 0:
        WYJ = KATALOG / f"szum_{round(args.szum * 100):02d}"
        WYJ.mkdir(exist_ok=True)
        rng = np.random.default_rng(RANDOM_STATE)
        wszystkie = sorted(y.unique())
        y = y.copy()
        for i in np.flatnonzero(rng.random(len(y)) < args.szum):  # zawsze na INNĄ klasę
            y.iloc[i] = rng.choice([k for k in wszystkie if k != y.iloc[i]])
        print(f"SZUM: zmieniono {int((y != y_czyste).sum())} z {len(y)} etykiet treningu → wyniki w {WYJ.name}/")
    model = zbuduj_model(symb)
    cv = StratifiedGroupKFold(n_splits=N_FOLDOW, shuffle=True, random_state=RANDOM_STATE)
    print(f"Trening: {len(X)} wierszy, {grupy.nunique()} grup, {y.nunique()} klas; "
          f"test ({n_test}) odłożony do Z6")
    print(f"Najmniej liczna klasa w treningu: {y.value_counts().idxmin()} ({y.value_counts().min()}) "
          f"≥ {N_FOLDOW} foldów")

    # 1. GridSearchCV na treningu ---------------------------------------------------------------
    szukaj = GridSearchCV(model, SIATKA, scoring=METRYKA, cv=cv, return_train_score=True, refit=False)
    szukaj.fit(X, y, groups=grupy)
    r = pd.DataFrame(szukaj.cv_results_)
    tab = pd.DataFrame({
        "max_depth": r["param_drzewo__max_depth"].apply(lambda v: "None" if v is None or
                                                        (isinstance(v, float) and np.isnan(v)) else int(v)),
        "min_samples_leaf": r["param_drzewo__min_samples_leaf"].astype(int),
        "f1_macro_trening": r["mean_train_score"].round(4),
        "f1_macro_cv_srednia": r["mean_test_score"].round(4),
        "f1_macro_cv_odch": r["std_test_score"].round(4),
    })
    zl = [zloznosc(model, X, y, p) for p in r["params"]]
    tab["liscie"] = [a for a, _ in zl]
    tab["glebokosc_rzecz"] = [b for _, b in zl]
    tab["ranking_cv"] = r["rank_test_score"].astype(int)

    # Wybór: najlepsze macro-F1 CV; przy remisie (≤ TOLERANCJA) mniej liści, potem mniejsza głębokość
    najlepszy = r["mean_test_score"].max()
    kand = tab[r["mean_test_score"] >= najlepszy - TOLERANCJA_REMISU]
    kand = kand.assign(_md=kand["max_depth"].replace("None", 10**6).astype(int))
    kand = kand.sort_values(["liscie", "glebokosc_rzecz", "_md", "min_samples_leaf"],
                            ascending=[True, True, True, False])
    idx = kand.index[0]
    params = r.loc[idx, "params"]
    tab["wybrany"] = tab.index == idx
    tab.to_csv(WYJ / "wyniki_cv.csv", index=False)
    print("\n=== Wyniki strojenia (ml/wyniki_cv.csv) ===")
    print(tab.to_string(index=False))
    print(f"\nWybrane: {params} (macro-F1 CV {r.loc[idx, 'mean_test_score']:.4f} ± "
          f"{r.loc[idx, 'std_test_score']:.4f}; kandydaci w remisie: {len(kand)})")

    # 2. Wykres głębokości (min_samples_leaf = 1) --------------------------------------------------
    g = tab[tab["min_samples_leaf"] == 1].copy()
    etyk = [str(v) if v != "None" else "bez limitu" for v in g["max_depth"]]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    xs = np.arange(len(g))
    ax.plot(xs, g["f1_macro_trening"], "o-", label="trening", color="#2b6cb0")
    ax.errorbar(xs, g["f1_macro_cv_srednia"], yerr=g["f1_macro_cv_odch"], fmt="s-", capsize=4,
                label="walidacja (CV, średnia ± odch.)", color="#dd6b20")
    ax.set_xticks(xs, etyk)
    ax.set_xlabel("max_depth (min_samples_leaf = 1)")
    ax.set_ylabel("macro-F1")
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    ax.set_title("macro-F1 względem głębokości drzewa (5 foldów, StratifiedGroupKFold)"
                 + (f"\nszum etykiet treningu {args.szum:.0%}" if args.szum > 0 else ""), fontsize=10)
    fig.tight_layout()
    fig.savefig(WYJ / "glebokosc.png", dpi=150)
    plt.close(fig)

    # 3. Predykcje out-of-fold dla wybranego ustawienia ------------------------------------------
    wybrany = sklearn.base.clone(model).set_params(**params)
    y_oof = cross_val_predict(wybrany, X, y, cv=cv, groups=grupy)
    p_oof = cross_val_predict(wybrany, X, y, cv=cv, groups=grupy, method="predict_proba")
    klasy = sorted(y.unique())  # kolejność = model.classes_ (alfabetyczna)

    rap = classification_report(y, y_oof, labels=klasy, output_dict=True, zero_division=0)
    rap_df = pd.DataFrame({k: rap[k] for k in klasy}).T[["precision", "recall", "f1-score", "support"]]
    rap_df.columns = ["precision", "recall", "f1", "support"]
    rap_df["support"] = rap_df["support"].astype(int)
    rap_df = rap_df.round(4).sort_values("f1")
    rap_df.to_csv(WYJ / "raport_klas.csv", index_label="klasa")
    cm = pd.DataFrame(confusion_matrix(y, y_oof, labels=klasy), index=klasy, columns=klasy)
    cm.to_csv(WYJ / "macierz_pomylek.csv", index_label="prawda \\ predykcja")

    macro_f1 = f1_score(y, y_oof, average="macro")
    bal_acc = balanced_accuracy_score(y, y_oof)
    acc = accuracy_score(y, y_oof)
    print("\n=== Raport klas (out-of-fold) ===")
    print(rap_df.to_string())
    print(f"macro-F1 {macro_f1:.4f} · balanced accuracy {bal_acc:.4f} · accuracy {acc:.4f}")
    if args.szum > 0:
        print(f"zgodność OOF z czystymi etykietami silnika: macro-F1 {f1_score(y_czyste, y_oof, average='macro'):.4f}")
    pary = [(a, b, int(cm.loc[a, b])) for a in klasy for b in klasy if a != b and cm.loc[a, b] > 0]
    pary.sort(key=lambda p: -p[2])
    print("Najczęstsze pomyłki OOF:", ", ".join(f"{a}→{b} ×{n}" for a, b, n in pary[:10]) or "brak")

    # 4. ROC (OvR) dla jednej klasy -----------------------------------------------------------------
    klasa_roc = args.klasa_roc or rap_df.index[0]
    j = klasy.index(klasa_roc)
    y_bin = (y == klasa_roc).astype(int)
    fpr, tpr, progi = roc_curve(y_bin, p_oof[:, j])
    auc_roc = auc(fpr, tpr)
    support = int(y_bin.sum())
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    ax.plot(fpr, tpr, drawstyle="steps-post", lw=2, color="#2b6cb0",
            label=f"ROC „{klasa_roc}” (OvR), AUC = {auc_roc:.3f}".replace(".", ","))
    ax.plot([0, 1], [0, 1], "--", color="grey", label="losowy model (AUC = 0,5)")
    ax.set_xlabel("odsetek fałszywych alarmów (FPR)")
    ax.set_ylabel("czułość (TPR)")
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title(f"ROC (one-vs-rest), CV out-of-fold na treningu\nklasa dodatnia: {klasa_roc}, "
                 f"support = {support}", fontsize=10)
    fig.tight_layout()
    fig.savefig(WYJ / "roc.png", dpi=150)
    plt.close(fig)
    print(f"\nROC: klasa {klasa_roc}, support {support}, AUC {auc_roc:.4f}, "
          f"{len(np.unique(p_oof[:, j]))} różnych wartości predict_proba")

    # 5. Zamrożenie: dopasowanie na CAŁYM treningu i zapis ---------------------------------------
    koncowy = sklearn.base.clone(model).set_params(**params).fit(X, y)
    if args.szum == 0:  # eksperyment z szumem tylko kontrolnie: bez zamrażania modelu
        joblib.dump(koncowy, WYJ / "model.joblib")
    d = koncowy.named_steps["drzewo"]
    info = {
        "data": date.today().isoformat(),
        "model": "Pipeline(OneHotEncoder(handle_unknown='ignore') + DecisionTreeClassifier)",
        "parametry": {
            "max_depth": params["drzewo__max_depth"],
            "min_samples_leaf": params["drzewo__min_samples_leaf"],
            "criterion": "gini",
            "random_state": RANDOM_STATE,
        },
        "glebokosc": int(d.get_depth()),
        "liscie": int(d.get_n_leaves()),
        "cechy_X": cechy,
        "etykieta": y_kol,
        "klasy": [str(k) for k in koncowy.classes_],
        "metryka_wyboru": METRYKA,
        "wynik_cv": {"srednia": round(float(r.loc[idx, "mean_test_score"]), 4),
                     "odch_std": round(float(r.loc[idx, "std_test_score"]), 4)},
        "regula_wyboru": f"najwyższe średnie macro-F1 w CV; remis (różnica ≤ {TOLERANCJA_REMISU}) → mniej liści, "
                         "potem mniejsza głębokość, mniejszy limit max_depth i większe min_samples_leaf",
        "walidacja": {
            "schemat": f"StratifiedGroupKFold(n_splits={N_FOLDOW}, shuffle=True, random_state={RANDOM_STATE})",
            "grupa": "identyczna kombinacja wejść: " + ", ".join(cechy),
            "zbior": "tylko trening",
            "n_trening": int(len(X)),
            "n_grup_trening": int(grupy.nunique()),
            "liczba_ustawien": int(len(tab)),
        },
        "out_of_fold": {"macro_f1": round(float(macro_f1), 4), "balanced_accuracy": round(float(bal_acc), 4),
                        "accuracy": round(float(acc), 4)},
        "roc": {"klasa_dodatnia": klasa_roc, "strategia": "one-vs-rest", "support": support,
                "zbior": "CV out-of-fold na treningu", "auc": round(float(auc_roc), 4)},
        "szum_etykiet_treningu": args.szum,
        "test": f"nieużywany ({n_test} wierszy z ml/podzial.json → test_sample_ids), ocena dopiero w Z6",
        "wersje": {"scikit-learn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__},
    }
    (WYJ / "model_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Zapisano {'ml/model.joblib i ' if args.szum == 0 else ''}{WYJ.relative_to(KATALOG.parent)}/model_info.json (głębokość {info['glebokosc']}, liście {info['liscie']})")


if __name__ == "__main__":
    main()
