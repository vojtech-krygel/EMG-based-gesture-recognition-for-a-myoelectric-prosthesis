#Pásmová propust (např. 20–95 Hz, Butterworth 4. řádu, scipy.signal.butter + filtfilt). Pozor na Nyquistovu frekvenci při 200 Hz.
#Volitelně notch filtr 50 Hz.
#Normalizace po kanálech (z-score, počítaná jen z trénovacích dat).
import numpy as np
from scipy.signal import butter, sosfiltfilt, iirnotch, filtfilt

KANALY = [f"channel{i}" for i in range(1, 9)]


def odhad_fs(data):
    """Vzorkovací frekvence z časové osy (time je v ms)."""
    prvni = data[data["nahravka"] == data["nahravka"].iloc[0]]
    return 1000.0 / np.median(np.diff(prvni["time"].to_numpy()))


def filtruj(data, fs=None, f_low=20, f_high=95, notch=True):
    """Pásmová propust (Butterworth 4. řádu) + volitelný notch 50 Hz, po nahrávkách."""
    if fs is None:
        fs = odhad_fs(data)
    print(f"fs = {fs:.1f} Hz (Nyquist {fs/2:.1f} Hz)")

    sos = butter(4, [f_low, f_high], btype="band", fs=fs, output="sos")
    b_n, a_n = iirnotch(50, Q=30, fs=fs)

    out = data.copy()
    for _, idx in out.groupby("nahravka").groups.items():
        sig = out.loc[idx, KANALY].to_numpy(dtype=float)
        sig = sosfiltfilt(sos, sig, axis=0)
        if notch:
            sig = filtfilt(b_n, a_n, sig, axis=0)
        out.loc[idx, KANALY] = sig
    return out
