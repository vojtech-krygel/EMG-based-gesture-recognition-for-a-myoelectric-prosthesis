from loading import loading
from preprocessing import filtruj
from windowing import vytvor_okna
import numpy as np

data = loading()
data_f = filtruj(data, f_low=20, f_high=450)
X, y, proband, nahr = vytvor_okna(data_f, delka=200, krok=100)
np.savez("okna_200ms.npz", X=X, y=y, proband=proband, nahr=nahr)

print(X.shape, y.shape, proband.shape)
print(np.unique(y, return_counts=True))
