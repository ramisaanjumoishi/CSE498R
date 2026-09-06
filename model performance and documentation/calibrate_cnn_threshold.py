"""
BDLungNet — CNN Threshold Calibration (no retraining needed)
====================================================================
EfficientNet's AUC (0.956) shows it CAN separate the classes well —
its problem is where argmax draws the line, not the underlying
features. It defaults to predicting Benign too often (92.9% Benign
recall but only 61.8% Malignant recall). This script loads the
already-trained model, searches for a decision boost on the MALIGNANT
class using the VALIDATION set only, then applies that single chosen
setting to the test set once. Searching on val and evaluating once on
test avoids tuning directly against the number you report.

Run for "efficientnet" (the main target). You can also try it on
"densenet" — it's already solid, but Benign recall (68.6%) has room
too.
"""

import os, json, zipfile
import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, recall_score, accuracy_score
from PIL import Image

# ─────────────────────────────────────────────────────────────
# 0. CONFIG
# ─────────────────────────────────────────────────────────────
MODEL_NAME = "efficientnet"     # <-- or "densenet"

from google.colab import drive
drive.mount('/content/drive')

DRIVE_BASE   = "/content/drive/MyDrive/BDLungNet"
OUTPUT_DIR   = f"{DRIVE_BASE}/output"
LOCAL_CT_DIR = "/content/Dataset"
ZIP_PATH     = f"{DRIVE_BASE}/Dataset.zip"
IMG_SIZE     = 224
BATCH_SIZE   = 32

if not os.path.exists(LOCAL_CT_DIR):
    print("Local Dataset/ missing (fresh runtime) — re-unzipping from Drive...")
    with zipfile.ZipFile(ZIP_PATH, 'r') as z:
        z.extractall("/content")

# ─────────────────────────────────────────────────────────────
# 1. LOAD SPLITS + TRAINED MODEL
# ─────────────────────────────────────────────────────────────
val_paths = np.load(f"{OUTPUT_DIR}/image_splits/val_paths.npy", allow_pickle=True)
val_labels = np.load(f"{OUTPUT_DIR}/image_splits/val_labels.npy", allow_pickle=True)
test_paths = np.load(f"{OUTPUT_DIR}/image_splits/test_paths.npy", allow_pickle=True)
test_labels = np.load(f"{OUTPUT_DIR}/image_splits/test_labels.npy", allow_pickle=True)
label_map = np.load(f"{OUTPUT_DIR}/image_splits/label_map.npy", allow_pickle=True).item()
inv_label_map = {v: k for k, v in label_map.items()}
MALIGNANT_IDX = label_map["Malignant"]

y_val  = np.array([label_map[l] for l in val_labels])
y_test = np.array([label_map[l] for l in test_labels])

# The saved model has a Lambda layer wrapping the backbone-specific
# preprocess_input function. Keras 3's .keras format only stores the
# function's NAME inside a Lambda layer, not where to import it from —
# so load_model() needs to be told explicitly what "preprocess_input"
# refers to via custom_objects, or it can't deserialize that layer.
def get_preprocess_fn(name):
    if name == "efficientnet":
        return keras.applications.efficientnet.preprocess_input
    elif name == "densenet":
        return keras.applications.densenet.preprocess_input
    raise ValueError(f"Unknown MODEL_NAME: {name}")

preprocess_fn = get_preprocess_fn(MODEL_NAME)
model = keras.models.load_model(
    f"{OUTPUT_DIR}/models/cnn_{MODEL_NAME}.keras",
    custom_objects={"preprocess_input": preprocess_fn},
)
print(f"Loaded {MODEL_NAME} model.")

def _load_image(path):
    path = path.numpy().decode("utf-8")
    img = Image.open(path).convert("L").resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)
    arr = np.asarray(img, dtype=np.float32)
    arr = np.stack([arr, arr, arr], axis=-1)
    return arr

def load_image_tf(path, label):
    img = tf.py_function(_load_image, [path], tf.float32)
    img.set_shape((IMG_SIZE, IMG_SIZE, 3))
    return img, label

def make_dataset(paths, labels):
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    ds = ds.map(load_image_tf, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(BATCH_SIZE)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds

val_ds = make_dataset(val_paths, y_val)
test_ds = make_dataset(test_paths, y_test)

# ─────────────────────────────────────────────────────────────
# 2. GET PROBABILITIES ONCE
# ─────────────────────────────────────────────────────────────
val_probs = model.predict(val_ds)
test_probs = model.predict(test_ds)

# ─────────────────────────────────────────────────────────────
# 3. SEARCH FOR A MALIGNANT-CLASS BOOST ON VALIDATION ONLY
#    adjusted_probs = probs * boost_vector, then argmax
#    Objective favors catching Malignant cases (clinically the
#    costly miss) while still tracking overall accuracy.
# ─────────────────────────────────────────────────────────────
def apply_boost(probs, boost):
    boost_vector = np.ones(3)
    boost_vector[MALIGNANT_IDX] = boost
    return probs * boost_vector

best_boost, best_score = 1.0, -1
for boost in np.arange(1.0, 3.05, 0.1):
    pred = np.argmax(apply_boost(val_probs, boost), axis=1)
    rec_malignant = recall_score(y_val, pred, labels=[MALIGNANT_IDX], average="macro")
    acc = accuracy_score(y_val, pred)
    score = 0.7 * rec_malignant + 0.3 * acc     # weight clinical priority, but not exclusively
    if score > best_score:
        best_score, best_boost = score, boost

print(f"Chosen Malignant-class boost (selected on validation set): {best_boost:.2f}")

# ─────────────────────────────────────────────────────────────
# 4. APPLY THE CHOSEN BOOST TO THE TEST SET — ONCE
# ─────────────────────────────────────────────────────────────
y_pred = np.argmax(apply_boost(test_probs, best_boost), axis=1)

print(f"\n=== CALIBRATED TEST RESULTS: {MODEL_NAME} (boost={best_boost:.2f}) ===")
print(classification_report(y_test, y_pred, target_names=[inv_label_map[i] for i in range(3)]))
cm = confusion_matrix(y_test, y_pred)
print("Confusion matrix (rows=true, cols=pred):\n", cm)
auc = roc_auc_score(tf.one_hot(y_test, 3).numpy(), test_probs, multi_class="ovr")
print(f"AUC (unchanged by calibration, ranking is the same): {auc:.4f}")

results = {
    "model": MODEL_NAME,
    "calibration_boost_malignant": float(best_boost),
    "auc_ovr": float(auc),
    "confusion_matrix": cm.tolist(),
    "classification_report": classification_report(
        y_test, y_pred, target_names=[inv_label_map[i] for i in range(3)], output_dict=True
    ),
}
os.makedirs(f"{OUTPUT_DIR}/results", exist_ok=True)
with open(f"{OUTPUT_DIR}/results/cnn_{MODEL_NAME}_calibrated_results.json", "w") as f:
    json.dump(results, f, indent=2)
print(f"\nSaved to {OUTPUT_DIR}/results/cnn_{MODEL_NAME}_calibrated_results.json")
