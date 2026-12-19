from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


def loading(data_dir="EMG_data_for_gestures-master", verbose=True):
    """Načte všechny nahrávky probandů 01-36 a vrátí jeden DataFrame.

    Třída 0 (nepopsáno) se zde NEODSTRAŇUJE, protože je potřeba k okénkování
    po souvislých segmentech. Odfiltruješ ji až při tvorbě oken
    (nebo použij loading(...).query("`class` != 0")).
    """
    data_dir = Path(data_dir)
    tabulky = []

    for soubor in sorted(data_dir.rglob("*.txt")):
        if not soubor.parent.name.isdigit():     # přeskočí README apod.
            continue
        df = pd.read_csv(soubor, sep="\t")
        df["proband"] = soubor.parent.name
        df["nahravka"] = soubor.stem
        tabulky.append(df)

    if not tabulky:
        raise FileNotFoundError(f"V {data_dir.resolve()} nebyly nalezeny žádné nahrávky.")

    data = pd.concat(tabulky, ignore_index=True)

    if verbose:
        oznacena = data[data["class"] != 0]
        print(f"Načteno {data['proband'].nunique()} probandů, {len(tabulky)} nahrávek.")
        print(f"Celkem vzorků: {len(data)}, z toho popsaných (třída != 0): {len(oznacena)}")
    return data


def plot_gesture(data, gesto=2, proband=None, max_vzorku=2000, soubor_png=None):
    """Vykreslí surový signál všech 8 kanálů pro jedno gesto (první nalezená nahrávka)."""
    d = data if proband is None else data[data["proband"] == proband]
    d = d[d["class"] == gesto]
    if d.empty:
        print(f"Gesto {gesto} nenalezeno.")
        return

    prvni = d["nahravka"].iloc[0]
    d = d[d["nahravka"] == prvni].iloc[:max_vzorku]

    plt.figure(figsize=(12, 6))
    for k in range(1, 9):
        plt.plot(d[f"channel{k}"].to_numpy(), label=f"ch{k}")
    plt.title(f"Proband {d['proband'].iloc[0]}, nahrávka {prvni}, gesto {gesto}")
    plt.xlabel("Vzorek")
    plt.ylabel("EMG signál")
    plt.legend(loc="upper right", ncol=4)
    if soubor_png:
        plt.savefig(soubor_png, dpi=120)
    plt.show()


def class_counts(data):
    """Počet vzorků na třídu (bez třídy 0) a jejich podíl v %."""
    pocty = data[data["class"] != 0]["class"].value_counts().sort_index()
    return pd.DataFrame({"vzorky": pocty, "podil_%": (pocty / pocty.sum() * 100).round(1)})



