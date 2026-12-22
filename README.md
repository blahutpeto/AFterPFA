# AFterPFA

Predikcia rizika recidívy fibrilácie predsiení (FP) v 3.–12. mesiaci po prvej ablácii pulzným poľom (PFA) systémom Farapulse.
Projekt je súčasťou MSc práce *Predikcia recidívy fibrilácie predsiení po katétrovej ablácii pomocou strojového učenia* (VITA Academy, 2026) – autor: MUDr. Peter Blahut.

> **Upozornenie:** edukačný a výskumný nástroj. Model je natrénovaný na **syntetických dátach** a **nebol validovaný na pacientoch**. Nie je to zdravotnícka pomôcka a nesmie sa používať na diagnostiku, liečbu ani rozhodovanie o ablácii.

## Obsah repozitára

| Súbor | Popis |
|---|---|
| `generuj_dataset.py` | generátor syntetického datasetu 2000 pacientov (seed = 42) |
| `trenuj_model.py` | tréning a vyhodnotenie modelov (logistická regresia, Random Forest) |
| `app.py` | webová aplikácia v Streamlit (SK / EN / DE) |
| `af_recidiva_synteticky.csv` | vygenerovaný syntetický dataset |
| `model_lr.joblib` | natrénovaný model logistickej regresie (používa ho `app.py`) |
| `roc.png`, `kalibracia.png` | ROC krivka a kalibračná krivka modelov |
| `obr1_histogramy.png`, `obr2_recidiva_typ_fp.png`, `obr5_aplikacia.png` | obrázky z práce |
| `requirements.txt` | potrebné knižnice |

## Spustenie

Python 3.10 alebo novší.

```bash
pip install -r requirements.txt
python generuj_dataset.py      # vytvorí af_recidiva_synteticky.csv
python trenuj_model.py         # vytvorí model_lr.joblib, roc.png, kalibracia.png a vypíše metriky
streamlit run app.py           # spustí aplikáciu v prehliadači
```

Generátor aj tréning používajú pevný seed, takže opakované spustenie vytvorí rovnaký dataset a rovnaký model.

## Dáta

Syntetický dataset vychádza zo súhrnných údajov publikovaných štúdií a registrov o PFA katétrom FARAWAVE (MANIFEST-PF, EU-PORIA, FARADISE, ATHENA, ADVENT, ADVANTAGE AF, Eberl et al. 2026, Bisignani et al. 2025) a pre NT-proBNP zo štúdie Bruss et al. 2026. Časť efektov je odhadom autora (opis v práci, tabuľka 11). Recidíva sa generuje logistickým modelom; intercept je nastavený na celkovú recidívu približne 21 %.

## Model

- **10 parametrov:** typ FP, vek, BMI, čas od diagnózy FP, priemer ľavej predsiene (mm), LVEF, NT-proBNP, FP na EKG v deň výkonu, obštrukčné spánkové apnoe, arteriálna hypertenzia
- **Hlavný model:** logistická regresia (L2), **porovnávací model:** Random Forest
- **Rozdelenie dát:** 70 % tréning / 30 % test (stratifikácia), 5-násobná krížová validácia

## Výsledky (testovacia množina, 600 pacientov)

| Metrika | Logistická regresia | Random Forest |
|---|---|---|
| ROC-AUC (krížová validácia) | 0,700 ± 0,062 | 0,696 ± 0,055 |
| ROC-AUC (test) | 0,711 | 0,697 |
| Senzitivita (prah podľa Youdena) | 0,674 | 0,726 |
| Špecificita | 0,656 | 0,589 |
| Brierovo skóre | 0,157 | 0,160 |

Výsledky ukazujú, či postup funguje na syntetických dátach. Nepreukazujú klinickú presnosť – pred klinickým použitím je nutná validácia na reálnych dátach.

## Aplikácia

Používateľ zadá 10 parametrov (BMI sa dopočíta z výšky a hmotnosti) a dostane riziko recidívy v % a kategóriu: nízke (< 15 %), stredné (15–30 %), vysoké (> 30 %). Model platí iba pre prvú abláciu. Aplikácia neukladá žiadne údaje.
