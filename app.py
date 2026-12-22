"""AFterPFA (www.afterpfa.com) – webová aplikácia: riziko recidívy FP po ablácii Farapulse (Streamlit).
Jazyky: slovenčina, angličtina, nemčina.
Spustenie: streamlit run app.py

Chýbajúce údaje: povinné sú iba typ FP a vek. Ak niektorý číselný údaj chýba,
nahradí sa mediánom pre daný typ FP z tréningových dát.
"""
import joblib
import pandas as pd
import streamlit as st

# ---------------- Náhradné hodnoty pri chýbajúcom údaji ----------------
# Mediány z tréningovej množiny (70 %, 1400 pacientov) podľa typu FP: 0 = paroxyzmálna, 1 = perzistentná
NAHRADA = {
    0: {"bmi": 28.0, "cas_dg_mesiace": 23, "lp_mm": 41, "lvef": 60, "nt_probnp": 221.5},
    1: {"bmi": 28.15, "cas_dg_mesiace": 30, "lp_mm": 45, "lvef": 57, "nt_probnp": 479.0},
}

# ---------------- Preklady (SK / EN / DE) ----------------
T = {
    "SK": {
        "title": "Riziko recidívy FP po ablácii Farapulse",
        "warning": "Edukačný nástroj vytvorený na syntetických dátach. "
                   "Nie je to zdravotnícka pomôcka a nenahrádza klinické rozhodnutie.",
        "first": "Ide o prvú abláciu (de novo)",
        "redo": "Model je určený iba pre prvú abláciu. Pri redo výkone výsledok neplatí.",
        "hint": "Povinné sú iba typ FP a vek. Nevyplnené polia model nahradí typickou hodnotou.",
        "af_type": "Typ FP",
        "af_types": ["paroxyzmálna", "perzistentná"],
        "age": "Vek (roky)",
        "height": "Výška (cm)",
        "weight": "Hmotnosť (kg)",
        "dx_time": "Čas od diagnózy FP (mesiace)",
        "la_mm": "Priemer ľavej predsiene (mm)",
        "lvef": "LVEF (%)",
        "bnp": "NT-proBNP (pg/ml)",
        "af_ecg": "FP na EKG v deň výkonu",
        "osa": "Obštrukčné spánkové apnoe",
        "htn": "Arteriálna hypertenzia",
        "yes_no": ["nie", "áno"],
        "empty": "nezadané",
        "button": "Vypočítať riziko",
        "result": "Riziko recidívy v 3.–12. mesiaci",
        "cats": ["nízke", "stredné", "vysoké"],
        "caption": "Hranice kategórií: < 15 % nízke, 15–30 % stredné, > 30 % vysoké.",
        "bmi": "BMI: {bmi:.1f} kg/m².",
        "missing": "Chýbajúce údaje ({zoznam}) boli nahradené typickou hodnotou pre daný typ FP. "
                   "Odhad je preto menej presný.",
        "bmi_name": "BMI",
    },
    "EN": {
        "title": "Risk of AF recurrence after Farapulse ablation",
        "warning": "Educational tool developed on synthetic data. "
                   "It is not a medical device and does not replace clinical judgement.",
        "first": "First ablation (de novo)",
        "redo": "The model is intended for first ablation only. The result is not valid for redo procedures.",
        "hint": "Only AF type and age are required. Empty fields are replaced by a typical value.",
        "af_type": "AF type",
        "af_types": ["paroxysmal", "persistent"],
        "age": "Age (years)",
        "height": "Height (cm)",
        "weight": "Weight (kg)",
        "dx_time": "Time from AF diagnosis (months)",
        "la_mm": "Left atrial diameter (mm)",
        "lvef": "LVEF (%)",
        "bnp": "NT-proBNP (pg/ml)",
        "af_ecg": "AF on ECG on the day of the procedure",
        "osa": "Obstructive sleep apnoea",
        "htn": "Arterial hypertension",
        "yes_no": ["no", "yes"],
        "empty": "not entered",
        "button": "Calculate risk",
        "result": "Risk of recurrence in months 3–12",
        "cats": ["low", "intermediate", "high"],
        "caption": "Category thresholds: < 15 % low, 15–30 % intermediate, > 30 % high.",
        "bmi": "BMI: {bmi:.1f} kg/m².",
        "missing": "Missing data ({zoznam}) were replaced by a typical value for the AF type. "
                   "The estimate is therefore less precise.",
        "bmi_name": "BMI",
    },
    "DE": {
        "title": "Risiko eines VHF-Rezidivs nach Farapulse-Ablation",
        "warning": "Lehrwerkzeug, entwickelt mit synthetischen Daten. "
                   "Es ist kein Medizinprodukt und ersetzt keine klinische Entscheidung.",
        "first": "Erstablation (de novo)",
        "redo": "Das Modell gilt nur für die Erstablation. Bei Re-Ablation ist das Ergebnis nicht gültig.",
        "hint": "Pflichtangaben sind nur VHF-Typ und Alter. Leere Felder werden durch einen typischen Wert ersetzt.",
        "af_type": "VHF-Typ",
        "af_types": ["paroxysmal", "persistierend"],
        "age": "Alter (Jahre)",
        "height": "Größe (cm)",
        "weight": "Gewicht (kg)",
        "dx_time": "Zeit seit VHF-Diagnose (Monate)",
        "la_mm": "Durchmesser des linken Vorhofs (mm)",
        "lvef": "LVEF (%)",
        "bnp": "NT-proBNP (pg/ml)",
        "af_ecg": "VHF im EKG am Eingriffstag",
        "osa": "Obstruktive Schlafapnoe",
        "htn": "Arterielle Hypertonie",
        "yes_no": ["nein", "ja"],
        "empty": "nicht angegeben",
        "button": "Risiko berechnen",
        "result": "Rezidivrisiko im 3.–12. Monat",
        "cats": ["niedrig", "mittel", "hoch"],
        "caption": "Kategoriegrenzen: < 15 % niedrig, 15–30 % mittel, > 30 % hoch.",
        "bmi": "BMI: {bmi:.1f} kg/m².",
        "missing": "Fehlende Angaben ({zoznam}) wurden durch einen typischen Wert für den VHF-Typ ersetzt. "
                   "Die Schätzung ist daher weniger genau.",
        "bmi_name": "BMI",
    },
}

st.set_page_config(page_title="AFterPFA", page_icon="❤️")

jazyk = st.sidebar.radio("Jazyk / Language / Sprache", ["SK", "EN", "DE"], horizontal=True)
t = T[jazyk]

st.title("AFterPFA")
st.subheader(t["title"])
st.warning(t["warning"])

model = joblib.load("model_lr.joblib")

prva = st.checkbox(t["first"], value=True)
if not prva:
    st.error(t["redo"])
st.caption(t["hint"])

c1, c2 = st.columns(2)
with c1:
    typ = st.selectbox(t["af_type"], t["af_types"])
    vek = st.number_input(t["age"], 18, 90, 65)
    vyska = st.number_input(t["height"], 120, 220, None, placeholder=t["empty"])
    hmotnost = st.number_input(t["weight"], 35, 250, None, placeholder=t["empty"])
    cas = st.number_input(t["dx_time"], 0, 360, None, placeholder=t["empty"])
with c2:
    la_mm = st.number_input(t["la_mm"], 25, 70, None, placeholder=t["empty"])
    lvef = st.number_input(t["lvef"], 15, 75, None, placeholder=t["empty"])
    bnp = st.number_input(t["bnp"], 10, 10000, None, placeholder=t["empty"])
    fp_ekg = st.segmented_control(t["af_ecg"], t["yes_no"], default=t["yes_no"][0])
    osa = st.segmented_control(t["osa"], t["yes_no"], default=t["yes_no"][0])
    ht = st.segmented_control(t["htn"], t["yes_no"], default=t["yes_no"][0])

if st.button(t["button"], type="primary"):
    typ_fp = t["af_types"].index(typ)   # 0 = paroxyzmálna, 1 = perzistentná (vrátane dlhotrvajúcej)
    nahrada = NAHRADA[typ_fp]
    chyba = []                          # názvy nevyplnených údajov

    def cislo(hodnota, kluc, nazov):
        """Zadaná hodnota, alebo náhradná hodnota pri prázdnom poli."""
        if hodnota is None:
            chyba.append(nazov)
            return nahrada[kluc]
        return hodnota

    if vyska is None or hmotnost is None:
        bmi = nahrada["bmi"]
        chyba.append(t["bmi_name"])
    else:
        bmi = hmotnost / (vyska / 100) ** 2

    x = pd.DataFrame([{
        "vek": vek,
        "bmi": bmi,
        "cas_dg_mesiace": cislo(cas, "cas_dg_mesiace", t["dx_time"]),
        "lp_mm": cislo(la_mm, "lp_mm", t["la_mm"]),
        "lvef": cislo(lvef, "lvef", t["lvef"]),
        "nt_probnp": cislo(bnp, "nt_probnp", t["bnp"]),
        "fp_ekg": int(fp_ekg == t["yes_no"][1]),   # tlačidlo áno = 1, nie alebo nevybraté = 0
        "osa": int(osa == t["yes_no"][1]),
        "ht": int(ht == t["yes_no"][1]),
        "typ_fp": typ_fp,
    }])
    p = model.predict_proba(x)[0, 1]
    kat = t["cats"][0] if p < 0.15 else t["cats"][1] if p < 0.30 else t["cats"][2]
    st.metric(t["result"], f"{p:.0%}", kat, delta_color="off")
    if chyba:
        st.info(t["missing"].format(zoznam=", ".join(chyba)))
    st.caption((t["bmi"].format(bmi=bmi) + " " if t["bmi_name"] not in chyba else "") + t["caption"])
