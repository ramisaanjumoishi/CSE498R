"""
BDLungNet — ANN Ensemble (blend Wide&Deep + Res-MLP)
====================================================================
A quick, free way to nudge the ANN toward its ceiling: blend the two
models' predicted probabilities. The blend weight is chosen on the
VALIDATION set (maximizing AUC), then applied once to the test set —
same no-leakage principle as the CNN calibration script.

This will NOT get you to 80-90% — see the chat explanation for why
that's an information ceiling in the current CSV2-only data, not a
model problem. This closes some of the gap between your best single
model (0.734 AUC) and the ~0.75 AUC ceiling established by classical
baselines on the same features.
"""

import os, json
import numpy as np
from tensorflow import keras
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

from google.colab import drive
drive.mount('/content/drive')

DRIVE_BASE = "/content/drive/MyDrive/BDLungNet"
OUTPUT_DIR = f"{DRIVE_BASE}/output"

X_val   = np.load(f"{OUTPUT_DIR}/clinical/X_val.npy")
y_val   = np.load(f"{OUTPUT_DIR}/clinical/y_val.npy")
X_test  = np.load(f"{OUTPUT_DIR}/clinical/X_test.npy")
y_test  = np.load(f"{OUTPUT_DIR}/clinical/y_test.npy")

wide_deep = keras.models.load_model(f"{OUTPUT_DIR}/models/ann_wide_deep.keras")
res_mlp   = keras.models.load_model(f"{OUTPUT_DIR}/models/ann_res_mlp.keras")

val_probs_wd  = wide_deep.predict(X_val).ravel()
val_probs_rm  = res_mlp.predict(X_val).ravel()
test_probs_wd = wide_deep.predict(X_test).ravel()
test_probs_rm = res_mlp.predict(X_test).ravel()

# Search blend weight w on validation only: blended = w*wide_deep + (1-w)*res_mlp
best_w, best_auc = 0.5, -1
for w in np.arange(0.0, 1.01, 0.05):
    blended_val = w * val_probs_wd + (1 - w) * val_probs_rm
    auc = roc_auc_score(y_val, blended_val)
    if auc > best_auc:
        best_auc, best_w = auc, w

print(f"Chosen blend weight (selected on validation set): {best_w:.2f} * wide_deep + {1-best_w:.2f} * res_mlp")
print(f"Validation AUC at that weight: {best_auc:.4f}")

blended_test = best_w * test_probs_wd + (1 - best_w) * test_probs_rm
y_pred = (blended_test >= 0.5).astype(int)

print("\n=== ENSEMBLE TEST RESULTS ===")
print(classification_report(y_test, y_pred, target_names=["Died", "Survived"]))
cm = confusion_matrix(y_test, y_pred)
print("Confusion matrix (rows=true, cols=pred):\n", cm)
auc = roc_auc_score(y_test, blended_test)
print(f"Test AUC: {auc:.4f}")

results = {
    "model": "ensemble_wide_deep_res_mlp",
    "blend_weight_wide_deep": float(best_w),
    "auc": float(auc),
    "confusion_matrix": cm.tolist(),
    "classification_report": classification_report(
        y_test, y_pred, target_names=["Died", "Survived"], output_dict=True
    ),
}
os.makedirs(f"{OUTPUT_DIR}/results", exist_ok=True)
with open(f"{OUTPUT_DIR}/results/ann_ensemble_results.json", "w") as f:
    json.dump(results, f, indent=2)
print(f"\nSaved to {OUTPUT_DIR}/results/ann_ensemble_results.json")
