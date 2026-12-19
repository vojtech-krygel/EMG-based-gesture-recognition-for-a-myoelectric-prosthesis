import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

d = np.load("okna_200ms.npz")
X, y, proband = d["X"], d["y"].astype(int), d["proband"]

# vyřadit třídu 7
maska = y != 7
X, y, proband = X[maska], y[maska], proband[maska]
print(X.shape, np.unique(y))

# pipeline: z-score se počítá jen z trénovací části v každém foldu
model = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis())

pred = cross_val_predict(model, X, y, groups=proband, cv=LeaveOneGroupOut())

print("Přesnost:", accuracy_score(y, pred))
print("Macro F1:", f1_score(y, pred, average="macro"))
print(confusion_matrix(y, pred))

for p in np.unique(proband):
    m = proband == p
    print(p, round(accuracy_score(y[m], pred[m]), 2))

nahr = d["nahr"][maska]
serie = np.array([str(n)[0] for n in nahr])   # název nahrávky začíná 1 nebo 2

vysledky = []
for p in np.unique(proband):
    tren = (proband == p) & (serie == "1")
    test = (proband == p) & (serie == "2")
    model.fit(X[tren], y[tren])
    vysledky.append(accuracy_score(y[test], model.predict(X[test])))

print("Within-subject přesnost:", np.mean(vysledky))