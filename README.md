# AFterPFA

Predikcia rizika recidívy fibrilácie predsiení (FP) v 3.–12. mesiaci po prvej ablácii systémom Farapulse (PFA).
Projekt je súčasťou MSc práce (VITA Academy) – autor: MUDr. Peter Blahut.

Web: www.afterpfa.com

> **Upozornenie:** edukačný nástroj vytvorený na syntetických dátach. Nie je to zdravotnícka pomôcka a nenahrádza klinické rozhodnutie.

## Obsah repozitára

| Súbor | Popis |
|---|---|
| `generuj_dataset.py` | generátor syntetického datasetu 2000 pacientov (seed = 42) |
| `trenuj_model.py` | tréning a vyhodnotenie modelov (logistická regresia, Random Forest) |
| `app.py` | webová aplikácia v Streamlit (SK / EN / DE) |
| `requirements.txt` | potrebné knižnice |

## Spustenie

```bash
pip install -r requirements.txt
python generuj_dataset.py      # vytvorí af_recidiva_synteticky.csv
python trenuj_model.py         # vytvorí model_lr.joblib, roc.png, kalibracia.png
streamlit run app.py           # spustí aplikáciu v prehliadači
```

## Model

- 10 parametrov: typ FP, BMI, čas od diagnózy, LAVI, vek, NT-proBNP, LVEF, FP na EKG v deň výkonu, OSA, hypertenzia
- hlavný model: logistická regresia; porovnávací model: Random Forest
- hodnotenie: ROC-AUC, senzitivita, špecificita, Brierovo skóre, kalibračná krivka
