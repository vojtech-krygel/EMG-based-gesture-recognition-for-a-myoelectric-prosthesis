import numpy as np
import pandas as pd
from features import priznaky_okna

def najdi_useky(trida):
    """Vrátí seznam (start, konec, třída) souvislých úseků stejné třídy.

    trida: pole tříd jedné nahrávky. Konec je exkluzivní (jako ve slicingu).
    """
    trida = np.asarray(trida)
    # místa, kde se třída změní oproti předchozímu vzorku
    zmeny = np.flatnonzero(trida[1:] != trida[:-1]) + 1
    starty = np.concatenate([[0], zmeny])
    konce = np.concatenate([zmeny, [len(trida)]])
    return [(s, k, trida[s]) for s, k in zip(starty, konce)]


KANALY = [f"channel{i}" for i in range(1, 9)]

def vytvor_okna(data, delka=40, krok=20):
    """Z DataFrame (po filtrování) vytvoří X, y a pole probandů.

    Okno nikdy nepřekročí hranici nahrávky ani změnu třídy.
    """
    X, y, proband, nahr = [], [], [], []

    for nahravka, d in data.groupby("nahravka"):
        signal = d[KANALY].to_numpy(dtype=float)
        trida = d["class"].to_numpy()
        id_probanda = d["proband"].iloc[0]

        for start, konec, t in najdi_useky(trida):
            if t == 0:                      # nepopsané úseky přeskočit
                continue
            for i in range(start, konec - delka + 1, krok):
                okno = signal[i:i + delka]
                X.append(priznaky_okna(okno))
                y.append(t)
                proband.append(id_probanda)
                nahr.append(nahravka)

    return np.array(X), np.array(y), np.array(proband), np.array(nahr)