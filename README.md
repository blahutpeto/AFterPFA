# AFterPFA – AF recurrence risk after pulsed field ablation (Farapulse)

**AFterPFA** is a machine learning model and Streamlit web app that predicts the risk of **atrial fibrillation (AF) recurrence** in months 3–12 after a **first catheter ablation with pulsed field ablation (PFA)** using the **Farapulse** system (FARAWAVE catheter). The model is a **logistic regression** with 10 routinely available clinical parameters, trained on a **synthetic dataset** derived from published PFA studies and registries.

The project is part of the MSc thesis *Prediction of atrial fibrillation recurrence after catheter ablation using machine learning* (VITA Academy, 2026) by Peter Blahut, MD.

> **Disclaimer:** educational and research tool only. The model was trained on **synthetic data** and has **not been validated in patients**. It is not a medical device and must not be used for diagnosis, treatment or decisions about ablation.

## Repository contents

| File | Description |
|---|---|
| `generuj_dataset.py` | synthetic dataset generator, 2,000 patients (seed = 42) |
| `trenuj_model.py` | model training and evaluation (logistic regression, Random Forest) |
| `app.py` | Streamlit web app (Slovak / English / German) |
| `af_recidiva_synteticky.csv` | generated synthetic dataset |
| `model_lr.joblib` | trained logistic regression model (used by `app.py`) |
| `roc.png`, `kalibracia.png` | ROC curve and calibration curve |
| `obr1_histogramy.png`, `obr2_recidiva_typ_fp.png`, `obr5_aplikacia.png` | figures from the thesis |
| `requirements.txt` | required Python packages |

## Quick start

Python 3.10 or newer.

```bash
pip install -r requirements.txt
python generuj_dataset.py      # creates af_recidiva_synteticky.csv
python trenuj_model.py         # creates model_lr.joblib, roc.png, kalibracia.png and prints metrics
streamlit run app.py           # starts the app in the browser
```

Both the generator and the training script use a fixed random seed, so every run reproduces the same dataset and the same model.

## Data

The synthetic dataset is based on summary data from published studies and registries of pulsed field ablation with the FARAWAVE catheter: MANIFEST-PF, EU-PORIA, FARADISE, ATHENA, ADVENT, ADVANTAGE AF, Eberl et al. 2026 and Bisignani et al. 2025; NT-proBNP data come from Bruss et al. 2026. Some effect sizes are the author's assumptions (documented in the thesis, Table 11). AF recurrence is generated with a logistic model; the intercept is set to an overall recurrence rate of about 21 %.

## Model

- **10 predictors:** AF type (paroxysmal / persistent), age, BMI, time since AF diagnosis, left atrial diameter (mm), LVEF, NT-proBNP, AF on ECG on the day of the procedure, obstructive sleep apnoea, arterial hypertension
- **Main model:** logistic regression (L2); **comparison model:** Random Forest
- **Data split:** 70 % training / 30 % test (stratified), 5-fold cross-validation
- **Outcome:** AF, atrial flutter or atrial tachycardia ≥ 30 s after the 90-day blanking period (days 91–365)

## Results (test set, 600 patients)

| Metric | Logistic regression | Random Forest |
|---|---|---|
| ROC-AUC (cross-validation) | 0.700 ± 0.062 | 0.696 ± 0.055 |
| ROC-AUC (test) | 0.711 | 0.697 |
| Sensitivity (Youden threshold) | 0.674 | 0.726 |
| Specificity | 0.656 | 0.589 |
| Brier score | 0.157 | 0.160 |

The results show that the workflow works on synthetic data. They do not demonstrate clinical accuracy; validation on real patient data is required before any clinical use.

## Web app

The user enters the patient's data (BMI is calculated from height and weight) and gets the risk of AF recurrence in % and a risk category: low (< 15 %), intermediate (15–30 %), high (> 30 %). Only AF type and age are required; a missing numeric value (e.g. NT-proBNP) is replaced by the median for the given AF type from the training data, and the app shows that the estimate is less precise. The model applies to first (de novo) ablation only. The app does not store any data.

Website: [afterpfa.streamlit.app](https://afterpfa.streamlit.app/)

## Keywords

atrial fibrillation · AF recurrence · pulsed field ablation · PFA · Farapulse · FARAWAVE · catheter ablation · pulmonary vein isolation · risk prediction · clinical prediction model · machine learning · logistic regression · scikit-learn · Streamlit · cardiology · electrophysiology
