"""
BDLungNet — Step 1b: Clinical Data Pipeline v2 (CSV2 ONLY)
================================================================
WHY THIS EXISTS: A mutual-information check found that CSV1 (the
5,000-row "Large Synthetic" file) carries ~zero measurable signal
against the survival target — every column, including Stage, Age,
Smoking_Status, and Tumor_Size, comes back at essentially 0 MI, and
survival sits at ~70% no matter what you condition on. CSV2 (1,782
rows), by contrast, has real signal, dominated by cancer_stage
(Stage I: 84% survival -> Stage IV: 21% survival, a clean gradient),
with smaller contributions from cholesterol_level and age.

Merging both meant ~74% of the training data was label-noise relative
to the features, which is why both ANN architectures converged to the
same ~0.57 AUC regardless of design — that convergence, across two very
different architectures, was the signal that the ceiling was in the
data, not the models.

THIS SCRIPT: trains on CSV2 alone. Since there's only one source now,
there's no need to restrict to the 6 columns that existed in both
files — this uses CSV2's full native feature set (bmi, cholesterol,
hypertension, asthma, etc. included).

Run this AFTER Step 1 (image pipeline doesn't need to be re-run — this
only replaces the clinical/ output). Then just re-run step3_ann_train.py
unchanged; it reads from the same X_train.npy / y_train.npy paths.
"""

import os, json, warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
warnings.filterwarnings("ignore")

from google.colab import drive
drive.mount('/content/drive')

DRIVE_BASE = "/content/drive/MyDrive/BDLungNet"
CSV2_PATH  = f"{DRIVE_BASE}/Lung_Cancer_Dataset.csv"
OUTPUT_DIR = f"{DRIVE_BASE}/output"
os.makedirs(f"{OUTPUT_DIR}/clinical", exist_ok=True)
os.makedirs(f"{OUTPUT_DIR}/reports", exist_ok=True)

print("=" * 60)
print("STEP 1b: CLINICAL PIPELINE v2 — CSV2 ONLY")
print("=" * 60)

df = pd.read_csv(CSV2_PATH)
print(f"Loaded CSV2: {df.shape}")

# ─────────────────────────────────────────────────────────────
# Target
# ─────────────────────────────────────────────────────────────
df["target"] = df["survived"].astype(str).str.strip().str.lower().map({"yes": 1, "no": 0})
df = df.dropna(subset=["target"])
df["target"] = df["target"].astype(int)
print("Target balance:\n", df["target"].value_counts(normalize=True))

# ─────────────────────────────────────────────────────────────
# Feature selection — CSV2's full native columns (minus IDs/dates/
# free text that don't belong in the model, per the MI check above)
# ─────────────────────────────────────────────────────────────
numeric_cols = ["age", "bmi", "cholesterol_level"]
binary_cols  = ["family_history", "hypertension", "asthma", "cirrhosis", "other_cancer"]
cat_cols     = ["gender", "smoking_status", "cancer_stage", "treatment_type"]
# Dropped: id, country (all Bangladesh), hospital (0 MI, high cardinality),
# diagnosis_date/end_treatment_date (dates; a derived duration feature
# risks leaking the outcome, since a cut-short treatment window can
# itself be a symptom of the death, not a cause)

for c in numeric_cols:
    df[c] = pd.to_numeric(df[c], errors="coerce")
    df[c] = df[c].fillna(df[c].median())

for c in binary_cols:
    df[c] = df[c].astype(str).str.strip().str.lower().map({"yes": 1, "no": 0}).fillna(0).astype(int)

for c in cat_cols:
    df[c] = df[c].fillna("Unknown").astype(str).str.strip()

df_encoded = pd.get_dummies(df, columns=cat_cols)

scaler = StandardScaler()
df_encoded[numeric_cols] = scaler.fit_transform(df_encoded[numeric_cols])

feature_cols = [
    c for c in df_encoded.columns
    if c not in ("target", "id", "country", "hospital", "diagnosis_date", "end_treatment_date", "survived")
]
X = df_encoded[feature_cols].values.astype(np.float32)
y = df_encoded["target"].values.astype(int)
print(f"Final feature matrix: {X.shape}")
print(f"Features used: {feature_cols}")

# ─────────────────────────────────────────────────────────────
# Split + save (same paths step3_ann_train.py already reads)
# ─────────────────────────────────────────────────────────────
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42)
print(f"Split -> train: {X_train.shape}, val: {X_val.shape}, test: {X_test.shape}")

np.save(f"{OUTPUT_DIR}/clinical/X_train.npy", X_train)
np.save(f"{OUTPUT_DIR}/clinical/y_train.npy", y_train)
np.save(f"{OUTPUT_DIR}/clinical/X_val.npy", X_val)
np.save(f"{OUTPUT_DIR}/clinical/y_val.npy", y_val)
np.save(f"{OUTPUT_DIR}/clinical/X_test.npy", X_test)
np.save(f"{OUTPUT_DIR}/clinical/y_test.npy", y_test)
with open(f"{OUTPUT_DIR}/clinical/feature_names.txt", "w") as f:
    f.write("\n".join(feature_cols))
with open(f"{OUTPUT_DIR}/clinical/scaler_params.json", "w") as f:
    json.dump(
        {c: {"mean": float(m), "scale": float(s)} for c, m, s in zip(numeric_cols, scaler.mean_, scaler.scale_)},
        f, indent=2,
    )

weights = compute_class_weight(class_weight="balanced", classes=np.array([0, 1]), y=y_train)
class_weight_dict = {0: weights[0], 1: weights[1]}
print("Class weights:", class_weight_dict)
with open(f"{OUTPUT_DIR}/reports/clinical_class_weights.json", "w") as f:
    json.dump(class_weight_dict, f, indent=2)

print("\nSTEP 1b COMPLETE. Now re-run step3_ann_train.py (unchanged) for both models.")
