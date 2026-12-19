# Rozpoznávání gest z EMG pro myoelektrickou protézu

Python pipeline, která z povrchového EMG signálu (8 kanálů) rozpozná gesto ruky. Projekt porovnává klasifikátory LDA, SVM (RBF) a random forest a hlavně ukazuje rozdíl mezi **within-subject** testem (model učený na stejném člověku) a **cross-subject** testem (model musí rozpoznat nového, dosud neviděného uživatele). Právě tento rozdíl vysvětluje, proč se myoelektrické protézy kalibrují na konkrétního uživatele.

## Dataset

[UCI – EMG data for gestures](https://archive.ics.uci.edu/dataset/481/emg+data+for+gestures)

- 36 probandů, náramek Myo, 8 kanálů, 2 nahrávky (série) na probanda
- 7 tříd: klid, pěst, flexe zápěstí, extenze zápěstí, radiální dukce, ulnární dukce, otevřená dlaň
- Třída 7 (otevřená dlaň) má jen malé množství oken (existuje jen u části probandů), proto je ve vyhodnocení **vynechána** a pracuje se se šesti třídami (1–6)

Data nejsou součástí repozitáře. Stáhni je z odkazu výše a rozbal do složky `EMG_data_for_gestures-master/` v kořeni projektu, tak aby existovala struktura `EMG_data_for_gestures-master/01/…`, `…/36/…`.

## Postup (pipeline)

1. **Načtení** (`loading.py`): sloučení všech nahrávek probandů 01–36 do jedné tabulky, přidání sloupců `proband` a `nahravka`.
2. **Předzpracování** (`preprocessing.py`): pásmová propust (Butterworth 4. řádu, nulová fáze přes `sosfiltfilt`) a notch filtr 50 Hz, filtruje se každá nahrávka zvlášť.
3. **Okénkování** (`windowing.py`): okna s 50% překryvem, která nikdy nepřekročí hranici nahrávky ani změnu gesta (okna se tvoří po souvislých segmentech stejné třídy).
4. **Příznaky** (`features.py`): pro každý kanál MAV, RMS, WL, ZC a SSC, tedy 5 × 8 = 40 příznaků na okno.
5. **Vyhodnocení** (`evaluace.py`):
   - *within-subject*: trénink na první sérii probanda, test na druhé (a obráceně), takže se překrývající okna nikdy nepropadnou z trénovací do testovací množiny,
   - *cross-subject*: leave-one-subject-out; normalizace (z-score) je součástí `Pipeline`, takže se počítá jen z trénovacích probandů.

## Výsledky

Okno 200 ms, všech 5 příznaků, 6 gest. Přesnost je průměr přes probandy (within) a přes všechna testovací okna (cross).

### Porovnání klasifikátorů

| Klasifikátor | Within-subject | Cross-subject (acc) | Cross-subject (macro F1) |
|---|---|---|---|
| LDA | 0,895 | 0,733 | 0,731 |
| SVM (RBF) | 0,900 | 0,817 | 0,817 |
| Random forest | 0,908 | 0,827 | 0,828 |

### Vliv délky okna (LDA)

| Okno | Within | Cross |
|---|---|---|
| 100 ms | 0,875 | 0,708 |
| 200 ms | 0,895 | 0,733 |
| 300 ms | 0,896 | 0,744 |

### Vliv sady příznaků (LDA, 200 ms)

| Příznaky | Within | Cross |
|---|---|---|
| MAV + RMS | 0,903 | 0,725 |
| všech 5 | 0,895 | 0,733 |

## Diskuse

- **Within vs. cross-subject.** Všechny modely dosahují within-subject přesnosti kolem 90 %, ale u nového uživatele klesá na 73–83 %. Příčinou je variabilita mezi lidmi: odlišná amplituda signálu, jiné nasazení náramku a anatomie. Praktický závěr je, že protéza potřebuje krátkou kalibraci pro konkrétního uživatele.
- **Různí probandi, různé výsledky.** U LDA se cross-subject přesnost mezi probandy pohybuje od 26 % do 93 %. Průměr tedy skrývá velký rozptyl: několik „těžkých“ probandů (např. 22, 07) výrazně stahuje výsledek dolů.
- **Klasifikátory.** Nelineární modely (SVM, RF) si v cross-subject testu vedou o 8–9 procentních bodů lépe než LDA, within-subject jsou rozdíly malé. LDA je naopak velmi rychlý a funguje i na malém množství kalibračních dat.
- **Chyby.** Z confusion matrix (LDA) vyplývá, že gesta často splývají s klidem u probandů se slabším signálem, a že se zaměňují anatomicky podobné dvojice (extenze ↔ radiální dukce, flexe ↔ ulnární dukce).
- **Délka okna.** Delší okno zlepšuje přesnost (méně šumu v příznacích), ale zvyšuje zpoždění ovládání. Zisk mezi 200 a 300 ms je malý, proto je 200 ms rozumný kompromis.
- **Sada příznaků.** Rozdíl mezi MAV+RMS a všemi pěti příznaky je v rámci tohoto experimentu malý (within dokonce mírně vyšší bez ZC/SSC), takže přidané příznaky pomáhají jen okrajově.

## Omezení

- Data jsou nativně vzorkována Myo na 200 Hz, v souborech jsou ale rozložena na časovou osu 1 ms (každá hodnota se opakuje zhruba 5×). Výsledky v tabulkách vznikly na takto načtených datech s horní mezí filtru 450 Hz. Správnější postup je převzorkovat zpět na 200 Hz, filtrovat pásmem 20–95 Hz a použít okna po 20/40/60 vzorcích (100/200/300 ms). Ovlivní to hlavně příznaky ZC a SSC.
- Tabulky délky okna a sady příznaků jsou spočítané jen pro LDA.
- Třída 7 je vynechána.
- Ladění hyperparametrů se nedělalo (výchozí nastavení SVM a RF).

## Spuštění

```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux / macOS
pip install -r requirements.txt

python main.py                 # vytvoří okna a uloží okna_200ms.npz
python evaluace.py             # spočítá tabulky A, B, C a uloží je do CSV
```

První spuštění `evaluace.py` chvíli trvá (filtrování a okénkování pro každou délku okna, SVM a RF ve 36 foldech).

## Struktura projektu

```
├── loading.py         načtení dat, statistiky, vykreslení signálu
├── preprocessing.py   filtrování
├── features.py        příznaky jednoho okna
├── windowing.py       okénkování po souvislých segmentech
├── evaluace.py        within-subject, cross-subject, vliv okna a příznaků
├── main.py            vytvoření oken pro 200 ms
├── results/           tabulky výsledků (CSV)
└── requirements.txt
```

## Možná rozšíření

- Převzorkování na 200 Hz a přepočet výsledků
- Majority voting přes posledních N predikcí pro vyhlazení výstupu
- Kalibrace na novém uživateli (normalizace po probandech nebo doladění modelu na krátké nahrávce)
- Živá demonstrace (Streamlit) a mapování gest na příkazy protézy, případně ROS topic

## Použité knihovny

`numpy`, `pandas`, `scipy`, `scikit-learn`, `matplotlib`
