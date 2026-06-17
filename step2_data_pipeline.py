"""


This script does:
  1. CT image preprocessing (resize, grayscale, normalize, augment)
  2. Train / Val / Test split for images (stratified 70/15/15)
  3. Clinical CSV merging and cleaning
  4. Feature encoding and scaling for ANN
  5. Train / Val / Test split for clinical data (same 70/15/15)
  6. Saves everything ready for model training
  7. Prints a full report so you can verify everything

HOW TO RUN:
    python step2_data_pipeline.py

REQUIREMENTS:
    pip install numpy pandas scikit-learn pillow matplotlib seaborn

FOLDER STRUCTURE EXPECTED:
    Dataset/
        Normal cases/      ← Normal CT images
        Bengin cases/      ← Benign CT images  (note: Mendeley spells it "Bengin")
        Malignant cases/   ← Malignant CT images

    Large_Synthetic_Lung_Cancer_Dataset__Bangladesh_Perspective_.csv
    Lung Cancer Dataset.csv

OUTPUT FILES CREATED:
    output/
        image_splits/
            train_paths.npy, train_labels.npy
            val_paths.npy,   val_labels.npy
            test_paths.npy,  test_labels.npy
        clinical/
            X_train.npy, y_train.npy
            X_val.npy,   y_val.npy
            X_test.npy,  y_test.npy
            feature_names.txt
            label_info.txt
        reports/
            dataset_report.txt
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')   # no display needed
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────────────────────
#  CONFIGURATION — change these paths to match your folder structure
# ─────────────────────────────────────────────────────────────────────────────

CT_BASE_DIR = "/tmp/ct_full/An Image Dataset of Advanced Imaging Techniques for Lung Cancer Diagnosis/Lung Cancer Diagnosis Dataset/Dataset"

# Subfolders for each class (note the typo "Bengin" is in the original dataset)
CT_CLASS_FOLDERS = {
    "Normal":    "Normal cases",
    "Benign":    "Bengin cases",
    "Malignant": "Malignant cases",
}

CSV1_PATH = "Large_Synthetic_Lung_Cancer_Dataset__Bangladesh_Perspective_.csv"
CSV2_PATH = "Lung Cancer Dataset.csv"

OUTPUT_DIR      = "output"
IMG_SPLIT_DIR   = os.path.join(OUTPUT_DIR, "image_splits")
CLINICAL_DIR    = os.path.join(OUTPUT_DIR, "clinical")
REPORT_DIR      = os.path.join(OUTPUT_DIR, "reports")
PLOTS_DIR       = os.path.join(OUTPUT_DIR, "plots")

IMAGE_SIZE      = (224, 224)   # resize target for CNN input
RANDOM_SEED     = 42
TRAIN_RATIO     = 0.70
VAL_RATIO       = 0.15
TEST_RATIO      = 0.15        # = 1 - TRAIN - VAL


# ─────────────────────────────────────────────────────────────────────────────
#  PART 1: CT IMAGE PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

def collect_image_paths(base_dir, class_folders):
    """
    Walks each class folder and returns two lists:
        all_paths  — absolute path to each image file
        all_labels — string label (Normal / Benign / Malignant)
    """
    all_paths, all_labels = [], []
    for label, folder in class_folders.items():
        folder_path = os.path.join(base_dir, folder)
        if not os.path.isdir(folder_path):
            print(f"  [WARNING] Folder not found: {folder_path}")
            continue
        for fname in sorted(os.listdir(folder_path)):
            if fname.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                all_paths.append(os.path.join(folder_path, fname))
                all_labels.append(label)
    return np.array(all_paths), np.array(all_labels)


def preprocess_single_image(img_path, size=IMAGE_SIZE):
    """
    Preprocessing steps for one CT image:
      1. Open image
      2. Convert to grayscale (CT scans are single-channel)
      3. Resize to target size using high-quality resampling
      4. Normalize pixel values to [0, 1]
      5. Stack to 3 channels (CNN pretrained models expect 3 channels)

    Returns: numpy array of shape (H, W, 3), dtype float32, values in [0,1]
    """
    img = Image.open(img_path).convert('L')          # Step 2: grayscale
    img = img.resize(size, Image.LANCZOS)             # Step 3: resize
    arr = np.array(img, dtype=np.float32) / 255.0    # Step 4: normalize
    arr = np.stack([arr, arr, arr], axis=-1)          # Step 5: 3 channels
    return arr


def split_image_dataset(paths, labels, train_r, val_r, seed):
    """
    Stratified split: train / val / test
    Stratified means each split keeps the same class proportions.
    """
    # First: separate test set
    test_r = 1.0 - train_r - val_r
    X_temp, X_test, y_temp, y_test = train_test_split(
        paths, labels,
        test_size=test_r,
        stratify=labels,
        random_state=seed
    )
    # Then: split remainder into train and val
    val_fraction_of_temp = val_r / (train_r + val_r)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp,
        test_size=val_fraction_of_temp,
        stratify=y_temp,
        random_state=seed
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def run_image_pipeline(report_lines):
    """Full CT image pipeline. Saves path arrays (not pixel arrays to save RAM)."""
    print("\n" + "="*60)
    print("PART 1: CT IMAGE PIPELINE")
    print("="*60)

    # --- Collect paths ---
    paths, labels = collect_image_paths(CT_BASE_DIR, CT_CLASS_FOLDERS)
    print(f"\n[1.1] Images found: {len(paths)}")
    unique, counts = np.unique(labels, return_counts=True)
    for u, c in zip(unique, counts):
        print(f"      {u}: {c} images ({c/len(paths)*100:.1f}%)")

    if len(paths) == 0:
        print("ERROR: No images found. Check CT_BASE_DIR path.")
        return None

    # --- Split ---
    X_train, X_val, X_test, y_train, y_val, y_test = split_image_dataset(
        paths, labels, TRAIN_RATIO, VAL_RATIO, RANDOM_SEED
    )
    print(f"\n[1.2] Split results (stratified 70/15/15):")
    print(f"      Train: {len(X_train)} images")
    print(f"      Val:   {len(X_val)} images")
    print(f"      Test:  {len(X_test)} images")

    # Verify stratification
    print(f"\n[1.3] Class distribution per split:")
    for split_name, y_split in [("Train", y_train), ("Val", y_val), ("Test", y_test)]:
        uc, cc = np.unique(y_split, return_counts=True)
        dist = {u: f"{c} ({c/len(y_split)*100:.0f}%)" for u, c in zip(uc, cc)}
        print(f"      {split_name}: {dist}")

    # --- Test preprocess one image ---
    sample = preprocess_single_image(X_train[0])
    print(f"\n[1.4] Preprocessed image shape: {sample.shape}")
    print(f"      Pixel range: [{sample.min():.3f}, {sample.max():.3f}]")
    print(f"      Pixel mean: {sample.mean():.3f}")

    # --- Save path arrays ---
    os.makedirs(IMG_SPLIT_DIR, exist_ok=True)
    np.save(os.path.join(IMG_SPLIT_DIR, "train_paths.npy"), X_train)
    np.save(os.path.join(IMG_SPLIT_DIR, "train_labels.npy"), y_train)
    np.save(os.path.join(IMG_SPLIT_DIR, "val_paths.npy"), X_val)
    np.save(os.path.join(IMG_SPLIT_DIR, "val_labels.npy"), y_val)
    np.save(os.path.join(IMG_SPLIT_DIR, "test_paths.npy"), X_test)
    np.save(os.path.join(IMG_SPLIT_DIR, "test_labels.npy"), y_test)

    # --- Save class labels mapping ---
    le = LabelEncoder()
    le.fit(labels)
    label_map = {cls: idx for idx, cls in enumerate(le.classes_)}
    print(f"\n[1.5] Label encoding: {label_map}")
    np.save(os.path.join(IMG_SPLIT_DIR, "label_map.npy"), label_map)

    # --- Class weight for imbalanced training ---
    class_weights = compute_class_weight(
        class_weight='balanced',
        classes=np.unique(y_train),
        y=y_train
    )
    cw_dict = dict(zip(np.unique(y_train), class_weights))
    print(f"\n[1.6] Class weights for imbalanced training: {cw_dict}")
    print("      (Use these in model.fit() to avoid bias toward Malignant class)")

    # --- Distribution plot ---
    os.makedirs(PLOTS_DIR, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    fig.suptitle('CT Image Dataset — Class Distribution per Split', fontsize=13, fontweight='bold')
    colors = ['#2196F3', '#4CAF50', '#F44336']
    for ax, (split_name, y_split) in zip(axes, [("Train", y_train), ("Val", y_val), ("Test", y_test)]):
        uc, cc = np.unique(y_split, return_counts=True)
        ax.bar(uc, cc, color=colors[:len(uc)], edgecolor='black', linewidth=0.5)
        ax.set_title(f'{split_name} (n={len(y_split)})', fontweight='bold')
        ax.set_ylabel('Count')
        for i, (u, c) in enumerate(zip(uc, cc)):
            ax.text(i, c + 5, str(c), ha='center', fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, 'image_class_distribution.png'), dpi=120, bbox_inches='tight')
    plt.close()
    print(f"\n[1.7] Plot saved: {PLOTS_DIR}/image_class_distribution.png")

    # --- Report ---
    report_lines.append("\n=== CT IMAGE PIPELINE ===")
    report_lines.append(f"Total images: {len(paths)}")
    for u, c in zip(unique, counts):
        report_lines.append(f"  {u}: {c} ({c/len(paths)*100:.1f}%)")
    report_lines.append(f"Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")
    report_lines.append(f"Image size after preprocessing: {IMAGE_SIZE} + 3 channels")
    report_lines.append(f"Label encoding: {label_map}")
    report_lines.append(f"Class weights: {cw_dict}")
    report_lines.append("Status: COMPLETE ✓")

    print("\n[PART 1 COMPLETE] Image pipeline done.")
    return label_map


# ─────────────────────────────────────────────────────────────────────────────
#  PART 2: CLINICAL DATA PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

def load_and_merge_csvs(csv1_path, csv2_path):
    """
    Loads both clinical CSVs and merges them into a single unified DataFrame.

    CSV1 has: demographic + environmental + clinical features → Survival_1_Year
    CSV2 has: clinical + comorbidity features → survived

    We map both to a common schema and concatenate.
    """
    print("\n" + "="*60)
    print("PART 2: CLINICAL DATA PIPELINE")
    print("="*60)

    # --- Load CSV1 ---
    df1 = pd.read_csv(csv1_path)
    print(f"\n[2.1] CSV1 loaded: {df1.shape[0]} rows, {df1.shape[1]} columns")

    # --- Load CSV2 ---
    df2 = pd.read_csv(csv2_path)
    print(f"[2.1] CSV2 loaded: {df2.shape[0]} rows, {df2.shape[1]} columns")

    # --- Map CSV1 to unified schema ---
    df1_mapped = pd.DataFrame({
        'source':             'csv1_synthetic_bangladesh',
        'age':                df1['Age'],
        'gender':             df1['Gender'].str.lower(),
        'smoking_status':     df1['Smoking_Status'],
        'cancer_stage':       df1['Stage'],
        'family_history':     df1['Family_History'],
        'bmi':                np.nan,                          # not in CSV1
        'hypertension':       'Unknown',
        'asthma':             'Unknown',
        'copd':               'Unknown',
        'air_pollution':      df1['Air_Pollution_Exposure'],   # CSV1-specific
        'biomass_fuel_use':   df1['Biomass_Fuel_Use'],         # CSV1-specific
        'factory_exposure':   df1['Factory_Exposure'],         # CSV1-specific
        'histology_type':     df1['Histology_Type'],
        'tumor_size_mm':      df1['Tumor_Size_mm'],
        'treatment_type':     df1['Treatment'],
        'survived':           df1['Survival_1_Year'].map({'Yes': 1, 'No': 0}),
    })

    # --- Map CSV2 to unified schema ---
    df2_mapped = pd.DataFrame({
        'source':             'csv2_bangladesh_hospitals',
        'age':                df2['age'],
        'gender':             df2['gender'].str.lower(),
        'smoking_status':     df2['smoking_status'],
        'cancer_stage':       df2['cancer_stage'],
        'family_history':     df2['family_history'],
        'bmi':                df2['bmi'],
        'hypertension':       df2['hypertension'],
        'asthma':             df2['asthma'],
        'copd':               'Unknown',                       # not in CSV2
        'air_pollution':      'Unknown',                       # not in CSV2
        'biomass_fuel_use':   'Unknown',                       # not in CSV2
        'factory_exposure':   'Unknown',                       # not in CSV2
        'histology_type':     'Unknown',                       # not in CSV2
        'tumor_size_mm':      np.nan,                          # not in CSV2
        'treatment_type':     df2['treatment_type'],
        'survived':           df2['survived'].map({'Yes': 1, 'No': 0}),
    })

    # --- Concatenate ---
    df = pd.concat([df1_mapped, df2_mapped], ignore_index=True)
    print(f"\n[2.2] Merged dataset: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"      CSV1 rows: {len(df1_mapped)} | CSV2 rows: {len(df2_mapped)}")
    return df


def clean_clinical_data(df):
    """
    Cleans the merged DataFrame:
    - Standardise string categories
    - Impute missing numeric values
    - Drop rows with missing target variable
    """
    print(f"\n[2.3] Cleaning clinical data...")

    # Drop rows with no target label
    before = len(df)
    df = df.dropna(subset=['survived'])
    print(f"      Rows dropped (no target): {before - len(df)}")

    # Standardise smoking_status
    sm_map = {
        'current smoker': 'Current_Smoker',
        'former smoker':  'Former_Smoker',
        'never smoked':   'Never_Smoked',
        'passive smoker': 'Passive_Smoker',
    }
    df['smoking_status'] = df['smoking_status'].str.lower().map(sm_map).fillna('Unknown')

    # Standardise gender
    df['gender'] = df['gender'].str.lower().map({'male': 'Male', 'female': 'Female'}).fillna('Unknown')

    # Standardise cancer_stage
    stage_map = {
        'Stage I':   'Stage_I',   'stage i':   'Stage_I',
        'Stage II':  'Stage_II',  'stage ii':  'Stage_II',
        'Stage III': 'Stage_III', 'stage iii': 'Stage_III',
        'Stage IV':  'Stage_IV',  'stage iv':  'Stage_IV',
    }
    df['cancer_stage'] = df['cancer_stage'].map(stage_map).fillna(df['cancer_stage'])

    # Standardise Yes/No columns
    for col in ['family_history', 'hypertension', 'asthma']:
        df[col] = df[col].str.lower().map({'yes': 'Yes', 'no': 'No'}).fillna('Unknown')

    # Impute numeric: fill NaN BMI with median from CSV2 rows
    bmi_median = df['bmi'].median()
    df['bmi'] = df['bmi'].fillna(bmi_median)
    print(f"      BMI NaN filled with median: {bmi_median:.1f}")

    # Impute tumor_size_mm with median from CSV1 rows
    ts_median = df['tumor_size_mm'].median()
    df['tumor_size_mm'] = df['tumor_size_mm'].fillna(ts_median)
    print(f"      Tumor size NaN filled with median: {ts_median:.1f} mm")

    print(f"      Final clean rows: {len(df)}")
    print(f"      Target distribution: Survived={df['survived'].sum()}, Died={len(df)-df['survived'].sum()}")
    return df


def encode_and_scale_features(df, report_lines):
    """
    Feature engineering:
    - Select features for model
    - One-hot encode categoricals
    - Scale numerics
    - Return X (features), y (target), feature names
    """
    print(f"\n[2.4] Feature encoding and scaling...")

    # --- Target ---
    y = df['survived'].astype(int).values

    # --- Select features ---
    # Binary/categorical features
    cat_features = [
        'gender',
        'smoking_status',
        'cancer_stage',
        'family_history',
        'hypertension',
        'asthma',
        'air_pollution',
        'biomass_fuel_use',
        'factory_exposure',
        'treatment_type',
    ]
    # Numeric features
    num_features = ['age', 'bmi', 'tumor_size_mm']

    # --- One-hot encode categoricals ---
    X_cat = pd.get_dummies(df[cat_features], prefix=cat_features, dummy_na=False)
    print(f"      Categorical features after one-hot: {X_cat.shape[1]} columns")

    # --- Scale numerics ---
    scaler = StandardScaler()
    X_num = pd.DataFrame(
        scaler.fit_transform(df[num_features]),
        columns=num_features
    )
    print(f"      Numeric features scaled: {X_num.shape[1]} columns")
    print(f"      Age: mean={df['age'].mean():.1f}, std={df['age'].std():.1f}")
    print(f"      BMI: mean={df['bmi'].mean():.1f}, std={df['bmi'].std():.1f}")

    # --- Combine ---
    X = pd.concat([X_num.reset_index(drop=True),
                   X_cat.reset_index(drop=True)], axis=1)
    feature_names = list(X.columns)
    X = X.values.astype(np.float32)

    print(f"      Total input features for ANN: {X.shape[1]}")
    print(f"      Total samples: {X.shape[0]}")

    # Save scaler parameters for inference later
    scaler_params = {
        'mean': scaler.mean_.tolist(),
        'scale': scaler.scale_.tolist(),
        'features': num_features
    }

    report_lines.append("\n=== CLINICAL DATA PIPELINE ===")
    report_lines.append(f"Total rows after merge and clean: {len(df)}")
    report_lines.append(f"Total ANN input features: {X.shape[1]}")
    report_lines.append(f"Target: survived (1=Yes, 0=No)")
    report_lines.append(f"Class balance: Survived={y.sum()} ({y.mean()*100:.1f}%), Died={len(y)-y.sum()}")

    return X, y, feature_names, scaler_params


def split_clinical_dataset(X, y, train_r, val_r, seed):
    """Stratified 70/15/15 split for clinical data."""
    test_r = 1.0 - train_r - val_r
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_r, stratify=y, random_state=seed
    )
    val_frac = val_r / (train_r + val_r)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_frac, stratify=y_temp, random_state=seed
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def run_clinical_pipeline(report_lines):
    """Full clinical data pipeline."""

    # Load and merge
    df_raw = load_and_merge_csvs(CSV1_PATH, CSV2_PATH)

    # Clean
    df_clean = clean_clinical_data(df_raw)

    # Encode and scale
    X, y, feature_names, scaler_params = encode_and_scale_features(df_clean, report_lines)

    # Split
    X_train, X_val, X_test, y_train, y_val, y_test = split_clinical_dataset(
        X, y, TRAIN_RATIO, VAL_RATIO, RANDOM_SEED
    )
    print(f"\n[2.5] Clinical split results (stratified 70/15/15):")
    print(f"      Train: {len(X_train)} samples | Survived: {y_train.sum()} ({y_train.mean()*100:.1f}%)")
    print(f"      Val:   {len(X_val)} samples   | Survived: {y_val.sum()} ({y_val.mean()*100:.1f}%)")
    print(f"      Test:  {len(X_test)} samples  | Survived: {y_test.sum()} ({y_test.mean()*100:.1f}%)")

    # Save arrays
    os.makedirs(CLINICAL_DIR, exist_ok=True)
    np.save(os.path.join(CLINICAL_DIR, 'X_train.npy'), X_train)
    np.save(os.path.join(CLINICAL_DIR, 'y_train.npy'), y_train)
    np.save(os.path.join(CLINICAL_DIR, 'X_val.npy'),   X_val)
    np.save(os.path.join(CLINICAL_DIR, 'y_val.npy'),   y_val)
    np.save(os.path.join(CLINICAL_DIR, 'X_test.npy'),  X_test)
    np.save(os.path.join(CLINICAL_DIR, 'y_test.npy'),  y_test)

    # Save feature names
    with open(os.path.join(CLINICAL_DIR, 'feature_names.txt'), 'w') as f:
        f.write('\n'.join(feature_names))
    print(f"\n[2.6] Feature names saved ({len(feature_names)} features)")

    # Save label info
    with open(os.path.join(CLINICAL_DIR, 'label_info.txt'), 'w') as f:
        f.write("Label encoding:\n  1 = Survived\n  0 = Died\n")

    # Save scaler params (needed during inference)
    import json
    with open(os.path.join(CLINICAL_DIR, 'scaler_params.json'), 'w') as f:
        json.dump(scaler_params, f, indent=2)

    # Class weights for imbalanced training
    cw = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
    cw_dict = dict(zip(np.unique(y_train).astype(int), cw))
    print(f"\n[2.7] Clinical class weights: {cw_dict}")

    # --- Plots ---
    # Feature importance preview (variance-based ranking)
    variances = X_train.var(axis=0)
    top_idx = np.argsort(variances)[::-1][:20]
    top_names = [feature_names[i] for i in top_idx]
    top_vars  = variances[top_idx]

    fig, axes = plt.subplots(1, 2, figsize=(16, 5))
    fig.suptitle('Clinical Dataset Analysis', fontsize=13, fontweight='bold')

    # Subplot 1: Top 20 features by variance
    axes[0].barh(range(20), top_vars[::-1], color='#2196F3', edgecolor='black', linewidth=0.4)
    axes[0].set_yticks(range(20))
    axes[0].set_yticklabels(top_names[::-1], fontsize=8)
    axes[0].set_xlabel('Variance (training set)')
    axes[0].set_title('Top 20 Features by Variance', fontweight='bold')

    # Subplot 2: Target class balance per split
    splits_y = [('Train', y_train), ('Val', y_val), ('Test', y_test)]
    split_names = [s[0] for s in splits_y]
    survived = [s[1].sum() for s in splits_y]
    died     = [len(s[1]) - s[1].sum() for s in splits_y]
    x_pos = np.arange(len(split_names))
    axes[1].bar(x_pos, survived, label='Survived', color='#4CAF50', edgecolor='black', linewidth=0.4)
    axes[1].bar(x_pos, died, bottom=survived, label='Died', color='#F44336', edgecolor='black', linewidth=0.4)
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(split_names)
    axes[1].set_ylabel('Count')
    axes[1].set_title('Target Distribution per Split', fontweight='bold')
    axes[1].legend()
    for i, (s, d) in enumerate(zip(survived, died)):
        axes[1].text(i, s/2, str(s), ha='center', color='white', fontweight='bold', fontsize=10)
        axes[1].text(i, s + d/2, str(d), ha='center', color='white', fontweight='bold', fontsize=10)

    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, 'clinical_analysis.png'), dpi=120, bbox_inches='tight')
    plt.close()
    print(f"[2.8] Plot saved: {PLOTS_DIR}/clinical_analysis.png")

    report_lines.append(f"Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")
    report_lines.append(f"Class weights: {cw_dict}")
    report_lines.append("Status: COMPLETE ✓")

    print("\n[PART 2 COMPLETE] Clinical pipeline done.")
    return feature_names, cw_dict


# ─────────────────────────────────────────────────────────────────────────────
#  PART 3: VERIFY AND FINAL REPORT
# ─────────────────────────────────────────────────────────────────────────────

def verify_outputs(report_lines):
    """Loads all saved .npy files and verifies they are correct."""
    print("\n" + "="*60)
    print("PART 3: VERIFICATION")
    print("="*60)

    all_ok = True

    # Image splits
    for split in ['train', 'val', 'test']:
        p_file = os.path.join(IMG_SPLIT_DIR, f'{split}_paths.npy')
        l_file = os.path.join(IMG_SPLIT_DIR, f'{split}_labels.npy')
        if os.path.exists(p_file) and os.path.exists(l_file):
            paths  = np.load(p_file, allow_pickle=True)
            labels = np.load(l_file, allow_pickle=True)
            # Verify a random image actually loads
            sample_arr = preprocess_single_image(paths[0])
            print(f"  Image {split}: {len(paths)} files, first image shape={sample_arr.shape} ✓")
        else:
            print(f"  [FAIL] Image {split} files not found")
            all_ok = False

    # Clinical splits
    for split in ['train', 'val', 'test']:
        x_file = os.path.join(CLINICAL_DIR, f'X_{split}.npy')
        y_file = os.path.join(CLINICAL_DIR, f'y_{split}.npy')
        if os.path.exists(x_file) and os.path.exists(y_file):
            X = np.load(x_file)
            y = np.load(y_file)
            print(f"  Clinical {split}: X={X.shape}, y={y.shape}, survived={y.sum()} ✓")
        else:
            print(f"  [FAIL] Clinical {split} files not found")
            all_ok = False

    report_lines.append(f"\n=== VERIFICATION ===")
    report_lines.append(f"All outputs valid: {all_ok}")
    return all_ok


def save_report(report_lines):
    """Saves the full dataset report to a text file."""
    os.makedirs(REPORT_DIR, exist_ok=True)
    report_path = os.path.join(REPORT_DIR, 'dataset_report.txt')
    with open(report_path, 'w') as f:
        f.write("BDLungNet — Step 2 Dataset Report\n")
        f.write("="*50 + "\n")
        f.write("\n".join(report_lines))
    print(f"\n[REPORT] Saved: {report_path}")


# ─────────────────────────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("\n" + "█"*60)
    print("  BDLungNet — STEP 2: DATA PREPROCESSING & SEGMENTATION")
    print("█"*60)

    report_lines = []

    # Run both pipelines
    label_map    = run_image_pipeline(report_lines)
    feature_names, cw = run_clinical_pipeline(report_lines)

    # Verify everything
    all_ok = verify_outputs(report_lines)

    # Save report
    save_report(report_lines)

    # Final summary
    print("\n" + "█"*60)
    print("  STEP 2 COMPLETE")
    print("█"*60)
    print(f"\n  Output folder: {OUTPUT_DIR}/")
    print(f"  ├── image_splits/")
    print(f"  │   ├── train_paths.npy + train_labels.npy")
    print(f"  │   ├── val_paths.npy   + val_labels.npy")
    print(f"  │   └── test_paths.npy  + test_labels.npy")
    print(f"  ├── clinical/")
    print(f"  │   ├── X_train.npy, y_train.npy")
    print(f"  │   ├── X_val.npy,   y_val.npy")
    print(f"  │   ├── X_test.npy,  y_test.npy")
    print(f"  │   ├── feature_names.txt")
    print(f"  │   └── scaler_params.json")
    print(f"  ├── plots/")
    print(f"  │   ├── image_class_distribution.png")
    print(f"  │   └── clinical_analysis.png")
    print(f"  └── reports/")
    print(f"      └── dataset_report.txt")
    print(f"\n  All outputs valid: {all_ok}")
    print(f"\n  NEXT STEP: Run step3_model_train.py")
    print("█"*60 + "\n")


if __name__ == "__main__":
    main()
