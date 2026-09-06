"""
BDLungNet — Step 1: Data Pipeline (FIXED VERSION)
====================================================
Run this entirely inside Google Colab.

WHAT CHANGED FROM THE OLD STEP 1 / STEP 2:
1. No more uploading 1,933 separate image files to Drive — that is what
   was failing. Instead: zip the Dataset/ folder ONCE on your computer,
   upload that single .zip to Drive, and this script unzips it inside
   Colab. One big file uploads far more reliably than ~1,933 small ones.
2. The zip is extracted to Colab's LOCAL disk (/content/Dataset), not
   read from the Drive mount. Local disk I/O is much faster than reading
   thousands of small files over the Drive mount — this also speeds up
   Phase 4/6 training later, since every batch re-reads images from disk.
3. This script merges ONLY the two synthetic clinical CSVs (5,000-row +
   1,782-row) — not the third literature-derived CSV, per your call to
   leave that one out for now.

BEFORE RUNNING, ON YOUR COMPUTER:
1. Zip the Dataset/ folder (containing "Normal cases/", "Bengin cases/",
   "Malignant cases/") into Dataset.zip.
   (Right-click the Dataset folder -> Compress / Send to > Zipped folder.
   Do NOT zip the parent folder — the three class folders must be at the
   top level of the zip.)
2. In Google Drive, create My Drive/BDLungNet/
3. Upload into that folder:
     - Dataset.zip
     - Large_Synthetic_Lung_Cancer_Dataset__Bangladesh_Perspective_.csv
     - Lung_Cancer_Dataset.csv
     - this script (step1_data_pipeline.py) — optional, for your records
4. In Colab: Runtime > Change runtime type > CPU is fine for this step,
   no GPU needed yet.

Just run this file's contents cell by cell (or as one script) in Colab.
"""

import os, json, zipfile, warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────
# 0. CONFIG — this is the only section you should need to edit
# ─────────────────────────────────────────────────────────────
from google.colab import drive
drive.mount('/content/drive')

DRIVE_BASE   = "/content/drive/MyDrive/BDLungNet"      # your Drive folder
ZIP_PATH     = f"{DRIVE_BASE}/Dataset.zip"              # the zip you uploaded
CSV1_PATH    = f"{DRIVE_BASE}/Large_Synthetic_Lung_Cancer_Dataset__Bangladesh_Perspective_.csv"
CSV2_PATH    = f"{DRIVE_BASE}/Lung_Cancer_Dataset.csv"
OUTPUT_DIR   = f"{DRIVE_BASE}/output"                   # results saved back to Drive
LOCAL_CT_DIR = "/content/Dataset"                       # fast local copy of images

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(f"{OUTPUT_DIR}/image_splits", exist_ok=True)
os.makedirs(f"{OUTPUT_DIR}/clinical", exist_ok=True)
os.makedirs(f"{OUTPUT_DIR}/reports", exist_ok=True)

# ─────────────────────────────────────────────────────────────
# PART 1 — CT IMAGES: unzip locally, verify, split
# ─────────────────────────────────────────────────────────────
print("=" * 60)
print("PART 1: CT IMAGE PIPELINE")
print("=" * 60)

if not os.path.exists(LOCAL_CT_DIR):
    print(f"Unzipping {ZIP_PATH} -> /content ...")
    with zipfile.ZipFile(ZIP_PATH, 'r') as z:
        z.extractall("/content")
    print("Unzip complete.")
else:
    print("Local Dataset/ already present, skipping unzip.")

# Folder names as they exist in the Mendeley download (note the "Bengin" typo
# is in the original dataset, not a mistake to fix)
CLASS_FOLDERS = {
    "Normal cases": "Normal",
    "Bengin cases": "Benign",
    "Malignant cases": "Malignant",
}

# If your zip extracted with different folder names, this will tell you —
# run os.listdir(LOCAL_CT_DIR) yourself to check before re-running.
print("Contents of", LOCAL_CT_DIR, ":", os.listdir(LOCAL_CT_DIR))

records = []
for folder_name, label in CLASS_FOLDERS.items():
    folder_path = os.path.join(LOCAL_CT_DIR, folder_name)
    if not os.path.isdir(folder_path):
        raise FileNotFoundError(
            f"Expected folder '{folder_path}' not found. "
            f"Check the exact folder names printed above and update "
            f"CLASS_FOLDERS if they differ."
        )
    files = [f for f in os.listdir(folder_path) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    for f in files:
        records.append({"path": os.path.join(folder_path, f), "label": label})
    print(f"  {label:10s}: {len(files)} images")

df_img = pd.DataFrame(records)
print(f"Total CT images found: {len(df_img)} (expected 1,933)")
assert len(df_img) > 0, "No images found — check ZIP_PATH and folder names."

# Stratified 70/15/15 split
train_df, temp_df = train_test_split(
    df_img, test_size=0.30, stratify=df_img["label"], random_state=42
)
val_df, test_df = train_test_split(
    temp_df, test_size=0.50, stratify=temp_df["label"], random_state=42
)
print(f"Split -> train: {len(train_df)}, val: {len(val_df)}, test: {len(test_df)}")

label_map = {"Benign": 0, "Malignant": 1, "Normal": 2}

for split_name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]:
    np.save(f"{OUTPUT_DIR}/image_splits/{split_name}_paths.npy", split_df["path"].values)
    np.save(f"{OUTPUT_DIR}/image_splits/{split_name}_labels.npy", split_df["label"].values)
np.save(f"{OUTPUT_DIR}/image_splits/label_map.npy", label_map)

# Class weights for the loss function
weights = compute_class_weight(
    class_weight="balanced",
    classes=np.array(list(label_map.keys())),
    y=df_img["label"].values,
)
class_weight_dict = {label_map[c]: w for c, w in zip(label_map.keys(), weights)}
print("Class weights:", class_weight_dict)
with open(f"{OUTPUT_DIR}/reports/image_class_weights.json", "w") as f:
    json.dump(class_weight_dict, f, indent=2)

print("PART 1 DONE.\n")

# ─────────────────────────────────────────────────────────────
# PART 2 — CLINICAL CSVs (the two synthetic ones only, for now)
# ─────────────────────────────────────────────────────────────
print("=" * 60)
print("PART 2: CLINICAL DATA PIPELINE (2 synthetic CSVs only)")
print("=" * 60)

csv1 = pd.read_csv(CSV1_PATH)
csv2 = pd.read_csv(CSV2_PATH)
print(f"CSV1 (Large Synthetic BD): {csv1.shape}")
print(f"  columns: {list(csv1.columns)}")
print(f"CSV2 (Lung Cancer Dataset): {csv2.shape}")
print(f"  columns: {list(csv2.columns)}")

# ── CHECK THIS BEFORE TRUSTING THE MERGE ───────────────────────────────
# The column names below are based on the field names documented for
# these two CSVs. Compare them against the printed columns above — if
# any name differs (capitalisation, underscore vs space, etc.), fix the
# COLMAP dictionaries here before continuing. This is the one part of
# the pipeline worth a manual sanity check.
# ────────────────────────────────────────────────────────────────────

COLMAP_CSV1 = {
    "age": "Age", "gender": "Gender", "smoking_status": "Smoking_Status",
    "stage": "Stage", "family_history": "Family_History",
    "treatment_type": "Treatment", "target": "Survival_1_Year",
}
COLMAP_CSV2 = {
    "age": "age", "gender": "gender", "smoking_status": "smoking_status",
    "stage": "cancer_stage", "family_history": "family_history",
    "treatment_type": "treatment_type", "target": "survived",
}

def unify(df, colmap, source_name):
    out = pd.DataFrame()
    for unified_col, src_col in colmap.items():
        out[unified_col] = df[src_col]
    out["data_source"] = source_name
    return out

u1 = unify(csv1, COLMAP_CSV1, "csv1_large_synthetic")
u2 = unify(csv2, COLMAP_CSV2, "csv2_lung_cancer_ds")
clinical = pd.concat([u1, u2], ignore_index=True)
print(f"Merged clinical rows: {len(clinical)} (expected 6,782)")

# Target -> binary 0/1 (0=Died, 1=Survived)
clinical["target"] = clinical["target"].astype(str).str.strip().str.lower().map(
    {"yes": 1, "no": 0, "survived": 1, "died": 0, "1": 1, "0": 0}
)
clinical = clinical.dropna(subset=["target"])
clinical["target"] = clinical["target"].astype(int)

# Impute
clinical["age"] = pd.to_numeric(clinical["age"], errors="coerce")
clinical["age"] = clinical["age"].fillna(clinical["age"].median())
for col in ["gender", "smoking_status", "stage", "family_history", "treatment_type"]:
    clinical[col] = clinical[col].fillna("Unknown").astype(str).str.strip()

# One-hot encode categoricals
cat_cols = ["gender", "smoking_status", "stage", "family_history", "treatment_type"]
clinical_encoded = pd.get_dummies(clinical, columns=cat_cols)

# Scale numeric
scaler = StandardScaler()
clinical_encoded["age"] = scaler.fit_transform(clinical_encoded[["age"]])

feature_cols = [c for c in clinical_encoded.columns if c not in ("target", "data_source")]
X = clinical_encoded[feature_cols].values.astype(np.float32)
y = clinical_encoded["target"].values.astype(int)
print(f"Final feature matrix: {X.shape}")

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=42
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42
)
print(f"Clinical split -> train: {X_train.shape}, val: {X_val.shape}, test: {X_test.shape}")

np.save(f"{OUTPUT_DIR}/clinical/X_train.npy", X_train)
np.save(f"{OUTPUT_DIR}/clinical/y_train.npy", y_train)
np.save(f"{OUTPUT_DIR}/clinical/X_val.npy", X_val)
np.save(f"{OUTPUT_DIR}/clinical/y_val.npy", y_val)
np.save(f"{OUTPUT_DIR}/clinical/X_test.npy", X_test)
np.save(f"{OUTPUT_DIR}/clinical/y_test.npy", y_test)
with open(f"{OUTPUT_DIR}/clinical/feature_names.txt", "w") as f:
    f.write("\n".join(feature_cols))
with open(f"{OUTPUT_DIR}/clinical/scaler_params.json", "w") as f:
    json.dump({"age_mean": float(scaler.mean_[0]), "age_scale": float(scaler.scale_[0])}, f, indent=2)

clinical_weights = compute_class_weight(class_weight="balanced", classes=np.array([0, 1]), y=y_train)
clinical_weight_dict = {0: clinical_weights[0], 1: clinical_weights[1]}
print("Clinical class weights:", clinical_weight_dict)
with open(f"{OUTPUT_DIR}/reports/clinical_class_weights.json", "w") as f:
    json.dump(clinical_weight_dict, f, indent=2)

print("PART 2 DONE.\n")
print("=" * 60)
print("STEP 1 COMPLETE. Everything is saved under:", OUTPUT_DIR)
print("Local CT images (fast, for training) are at:", LOCAL_CT_DIR)
print("=" * 60)
