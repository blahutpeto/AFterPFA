"""Tréning a vyhodnotenie modelov: logistická regresia (hlavný) a Random Forest."""
import json
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix, brier_score_loss
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance

df = pd.read_csv("af_recidiva_synteticky.csv")
CISELNE = ["vek", "bmi", "cas_dg_mesiace", "lp_mm", "lvef"]
LOG = ["nt_probnp"]
BINARNE = ["fp_ekg", "osa", "ht"]
KATEG = ["typ_fp"]
X = df[CISELNE + LOG + BINARNE + KATEG]
y = df["recidiva"]

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)

prep = ColumnTransformer([
    ("cis", StandardScaler(), CISELNE),
    ("log", Pipeline([("log", FunctionTransformer(np.log, feature_names_out="one-to-one")), ("sc", StandardScaler())]), LOG),
    ("bin", "passthrough", BINARNE),
    ("kat", OneHotEncoder(drop="first"), KATEG),
])

modely = {
    "Logistická regresia": Pipeline([("prep", prep), ("m", LogisticRegression(max_iter=1000))]),
    "Random Forest": Pipeline([("prep", prep), ("m", RandomForestClassifier(
        n_estimators=300, max_depth=6, min_samples_leaf=10, random_state=42))]),
}

vysledky = {}
fig_roc, ax_roc = plt.subplots(figsize=(5, 5))
fig_kal, ax_kal = plt.subplots(figsize=(5, 5))
cv = StratifiedKFold(5, shuffle=True, random_state=42)

for nazov, model in modely.items():
    cv_auc = cross_val_score(model, X_tr, y_tr, cv=cv, scoring="roc_auc")
    model.fit(X_tr, y_tr)
    p = model.predict_proba(X_te)[:, 1]
    fpr, tpr, thr = roc_curve(y_te, p)
    prah = thr[np.argmax(tpr - fpr)]                    # Youdenov index
    tn, fp, fn, tp = confusion_matrix(y_te, p >= prah).ravel()
    vysledky[nazov] = {
        "AUC_test": round(roc_auc_score(y_te, p), 3),
        "AUC_CV": f"{cv_auc.mean():.3f} ± {cv_auc.std():.3f}",
        "prah": round(float(prah), 3),
        "senzitivita": round(tp / (tp + fn), 3),
        "specificita": round(tn / (tn + fp), 3),
        "accuracy": round((tp + tn) / len(y_te), 3),
        "Brier": round(brier_score_loss(y_te, p), 3),
    }
    ax_roc.plot(fpr, tpr, label=f"{nazov} (AUC {vysledky[nazov]['AUC_test']})")
    fr, mp = calibration_curve(y_te, p, n_bins=10, strategy="quantile")
    ax_kal.plot(mp, fr, "o-", label=nazov)

ax_roc.plot([0, 1], [0, 1], "k--", lw=0.8)
ax_roc.set(xlabel="1 – špecificita", ylabel="Senzitivita", title="ROC krivka")
ax_roc.legend(); fig_roc.tight_layout(); fig_roc.savefig("roc.png", dpi=200)
ax_kal.plot([0, 1], [0, 1], "k--", lw=0.8)
ax_kal.set(xlabel="Predikované riziko", ylabel="Pozorovaná recidíva", title="Kalibrácia")
ax_kal.legend(); fig_kal.tight_layout(); fig_kal.savefig("kalibracia.png", dpi=200)

# OR z logistickej regresie (na 1 SD pri spojitých premenných)
lr = modely["Logistická regresia"]
mena = lr.named_steps["prep"].get_feature_names_out()
OR = pd.Series(np.exp(lr.named_steps["m"].coef_[0]), index=mena).round(2)
print(OR)
print(json.dumps(vysledky, indent=2, ensure_ascii=False))

# Permutačná dôležitosť prediktorov (pokles AUC po premiešaní premennej)
pi = permutation_importance(lr, X_te, y_te, scoring="roc_auc", n_repeats=20, random_state=42)
dolezitost = pd.Series(pi.importances_mean, index=X.columns).sort_values(ascending=False)
print((dolezitost / dolezitost.clip(lower=0).sum() * 100).round(1))

joblib.dump(lr, "model_lr.joblib")
