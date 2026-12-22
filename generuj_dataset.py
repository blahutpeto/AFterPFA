"""Generovanie syntetického datasetu – recidíva FP po ablácii Farapulse.

Každý pacient = 1 riadok. Hodnoty sa generujú z rozdelení a vzťahov
odvodených z literatúry (pozri kapitolu 4.2 a tabuľku parametrov).
Recidíva sa odvodí z logistického modelu: logit(p) = b0 + sum(b_i * x_i).
"""
import numpy as np
import pandas as pd

SEED = 42
N = 2000
CIEL_RECIDIVA = 0.21          # cieľová celková miera recidívy (3.–12. mesiac), MANIFEST-PF 21,9 %

rng = np.random.default_rng(SEED)


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


# 1) Typ FP: 0 = paroxyzmálna, 1 = perzistentná (vrátane dlhotrvajúcej perzistentnej)
typ_fp = rng.choice([0, 1], size=N, p=[0.65, 0.35])
pers = (typ_fp == 1).astype(int)

# 2) Vek (roky)
vek = rng.normal(64, 10, N).clip(18, 90)

# 3) BMI (kg/m2)
bmi = rng.normal(28, 4.5, N).clip(16, 55)

# 4) Čas od diagnózy FP po abláciu (mesiace) – dlhší pri perzistentnej FP
cas_dg = np.exp(np.log(24) + 0.3 * pers + rng.normal(0, 1.0, N)).clip(0, 360)

# 5) Priemer ľavej predsiene (mm) – závisí od typu FP, BMI a veku
lp_mm = (41 + 4 * pers + 0.25 * (bmi - 28) + 0.08 * (vek - 64)
         + rng.normal(0, 4.5, N)).clip(25, 70)

# 6) LVEF (%)
lvef = (rng.normal(61, 8, N) - 3 * pers).clip(15, 75)

# 7) NT-proBNP (pg/ml) – vyšší pri perzistentnej FP, staršom veku, väčšej ĽP, nižšej LVEF
log_bnp = (np.log(250) + 0.6 * pers + 0.02 * (vek - 64) + 0.04 * (lp_mm - 42)
           - 0.03 * (lvef - 58) + rng.normal(0, 0.7, N))
nt_probnp = np.exp(log_bnp).clip(10, 10000)

# 8) FP na EKG v deň výkonu
fp_ekg = rng.binomial(1, np.where(pers == 1, 0.60, 0.10))

# 9) Obštrukčné spánkové apnoe – častejšie pri vyššom BMI
osa = rng.binomial(1, sigmoid(-2.2 + 0.12 * (bmi - 28)))

# 10) Arteriálna hypertenzia – častejšia s vekom a BMI
ht = rng.binomial(1, sigmoid(0.3 + 0.05 * (vek - 64) + 0.06 * (bmi - 28)))

# --- Logistický model recidívy: koeficienty b = ln(OR) ---
# OR sú odvodené z HR v literatúre alebo sú expertným predpokladom (tabuľka 11)
b = {
    "pers": np.log(1.3),
    "bmi_5": np.log(1.3),          # na +5 kg/m2
    "cas_12": np.log(1.04),        # na +12 mesiacov
    "lp_5": np.log(1.2),           # na +5 mm priemeru ĽP
    "vek_10": np.log(1.3),         # na +10 rokov
    "bnp_log2": np.log(1.2),       # na zdvojnásobenie NT-proBNP
    "lvef_10": np.log(0.88),       # na +10 %
    "fp_ekg": np.log(1.7),
    "osa": np.log(1.3),
    "ht": np.log(1.15),
}
lin = (b["pers"] * pers
       + b["bmi_5"] * (bmi - 28) / 5
       + b["cas_12"] * (cas_dg - 24) / 12
       + b["lp_5"] * (lp_mm - 42) / 5
       + b["vek_10"] * (vek - 64) / 10
       + b["bnp_log2"] * np.log2(nt_probnp / 250)
       + b["lvef_10"] * (lvef - 58) / 10
       + b["fp_ekg"] * fp_ekg + b["osa"] * osa + b["ht"] * ht)

# b0 nájdeme bisekciou tak, aby priemerné riziko = CIEL_RECIDIVA
lo, hi = -10.0, 10.0
for _ in range(60):
    b0 = (lo + hi) / 2
    if sigmoid(b0 + lin).mean() > CIEL_RECIDIVA:
        hi = b0
    else:
        lo = b0

p = sigmoid(b0 + lin)
recidiva = rng.binomial(1, p)

df = pd.DataFrame({
    "typ_fp": typ_fp, "vek": vek.round(0), "bmi": bmi.round(1),
    "cas_dg_mesiace": cas_dg.round(0), "lp_mm": lp_mm.round(0),
    "lvef": lvef.round(0),
    "nt_probnp": nt_probnp.round(0), "fp_ekg": fp_ekg, "osa": osa, "ht": ht,
    "recidiva": recidiva,
})
df.to_csv("af_recidiva_synteticky.csv", index=False)
print(f"b0 = {b0:.3f}; pacientov: {len(df)}; recidíva: {df.recidiva.mean():.1%}")
print(df.describe().T.round(1))
