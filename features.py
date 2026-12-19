#Okna 200 ms (40 vzorků), překryv 50 %. Okno musí obsahovat jen jedno gesto.
#Příznaky pro každý kanál: MAV, RMS, WL (waveform length), ZC (zero crossings), SSC (slope sign changes). Dohromady 5 × 8 = 40 příznaků na okno.
#Výstup: matice X (okna × příznaky) a vektor y.

import numpy as np


def priznaky_okna(w):
    """w má tvar (40, 8): 40 vzorků, 8 kanálů. Vrátí 40 čísel."""
    mav = np.mean(np.abs(w), axis=0)
    rms = np.sqrt(np.mean(w ** 2, axis=0))
    wl = np.sum(np.abs(np.diff(w, axis=0)), axis=0)
    zc = np.sum(w[:-1] * w[1:] < 0, axis=0)

    d = np.diff(w, axis=0)
    ssc = np.sum(d[:-1] * d[1:] < 0, axis=0)

    return np.concatenate([mav, rms, wl, zc, ssc])