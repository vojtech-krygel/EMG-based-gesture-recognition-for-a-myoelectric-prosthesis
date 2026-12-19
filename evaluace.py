import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.metrics import accuracy_score, f1_score

from loading import loading
from preprocessing import filtruj
from windowing import vytvor_okna


# ---------- 1. Okna pro různé délky (spočítají se jednou a uloží) ----------
def nacti_okna(delka_ms):
    soubor = Path(f"okna_{delka_ms}ms.npz")
    if not soubor.exists():
        data = loading(verbose=False)
        data_f = filtruj(data, f_low=20, f_high=450)
        X, y, proband, nahr = vytvor_okna(data_f, delka=delka_ms, krok=delka_ms // 2)
        np.savez(soubor, X=X, y=y, proband=proband, nahr=nahr)
    d = np.load(soubor)
    X, y, proband, nahr = d["X"], d["y"].astype(int), d["proband"], d["nahr"]
    m = y != 7                                    # bez třídy 7
    serie = np.array([str(n)[0] for n in nahr[m]])
    return X[m], y[m], proband[m], serie


# ---------- 2. Vyhodnocení ----------
def novy_model(nazev):
    klasifikator = {
        "LDA": LinearDiscriminantAnalysis(),
        "SVM": SVC(kernel="rbf"),
        "RF": RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=0),
    }[nazev]
    return make_pipeline(StandardScaler(), klasifikator)


def cross_subject(X, y, proband, nazev="LDA"):
    pred = cross_val_predict(novy_model(nazev), X, y, groups=proband, cv=LeaveOneGroupOut())
    return accuracy_score(y, pred), f1_score(y, pred, average="macro")


def within_subject(X, y, proband, serie, nazev="LDA"):
    """Pro každého probanda: trénink na sérii 1 -> test na 2 a obráceně."""
    vysledky = []
    for p in np.unique(proband):
        for tr, te in [("1", "2"), ("2", "1")]:
            tren = (proband == p) & (serie == tr)
            test = (proband == p) & (serie == te)
            model = novy_model(nazev).fit(X[tren], y[tren])
            vysledky.append(accuracy_score(y[test], model.predict(X[test])))
    return np.mean(vysledky)


# Sloupce v X: MAV 0-7, RMS 8-15, WL 16-23, ZC 24-31, SSC 32-39
SADY = {
    "MAV+RMS": list(range(0, 16)),
    "všech 5": list(range(0, 40)),
}

if __name__ == "__main__":
    # ----- A) within vs cross-subject, 200 ms, všechny příznaky, 3 klasifikátory -----
    X, y, proband, serie = nacti_okna(200)
    radky = []
    for nazev in ["LDA", "SVM", "RF"]:
        print("Počítám", nazev, "...")
        w = within_subject(X, y, proband, serie, nazev)
        acc, f1 = cross_subject(X, y, proband, nazev)
        radky.append({"model": nazev, "within": round(w, 3),
                      "cross_acc": round(acc, 3), "cross_F1": round(f1, 3)})
    tab_a = pd.DataFrame(radky)
    print("\nA) Within vs cross-subject (200 ms)\n", tab_a)

    # ----- B) vliv délky okna (LDA, všechny příznaky) -----
    radky = []
    for delka in [100, 200, 300]:
        X, y, proband, serie = nacti_okna(delka)
        w = within_subject(X, y, proband, serie, "LDA")
        acc, _ = cross_subject(X, y, proband, "LDA")
        radky.append({"okno_ms": delka, "within": round(w, 3), "cross": round(acc, 3)})
    tab_b = pd.DataFrame(radky)
    print("\nB) Vliv délky okna (LDA)\n", tab_b)

    # ----- C) vliv sady příznaků (LDA, 200 ms) -----
    X, y, proband, serie = nacti_okna(200)
    radky = []
    for jmeno, sloupce in SADY.items():
        Xs = X[:, sloupce]
        w = within_subject(Xs, y, proband, serie, "LDA")
        acc, _ = cross_subject(Xs, y, proband, "LDA")
        radky.append({"priznaky": jmeno, "within": round(w, 3), "cross": round(acc, 3)})
    tab_c = pd.DataFrame(radky)
    print("\nC) Vliv sady příznaků (LDA, 200 ms)\n", tab_c)

    tab_a.to_csv("vysledky_A.csv", index=False)
    tab_b.to_csv("vysledky_B.csv", index=False)
    tab_c.to_csv("vysledky_C.csv", index=False)