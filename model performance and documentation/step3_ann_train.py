"""
BDLungNet — Step 3b: ANN Training (Wide & Deep or Residual MLP)
====================================================================
Your teammate is training the plain MLP (128->64->64) baseline ANN.
This script trains ONE of two alternative clinical-record architectures,
chosen to be genuinely different in how they process tabular data:

  - Wide & Deep (Cheng et al., 2016): a linear "wide" branch straight
    from the raw features (memorises direct feature/outcome links, e.g.
    ECOG=2 -> higher risk) added to a "deep" MLP branch that learns
    higher-order feature interactions. Good at combining memorization
    and generalization on structured clinical data.
  - Residual MLP: Dense blocks with skip connections, the same idea as
    ResNet but applied to tabular features instead of images. The skip
    connections let gradients flow through a deeper network without
    vanishing, so it can afford more depth than a plain MLP.

Run this script TWICE tonight:
  1. MODEL_NAME = "wide_deep"  -> run, let it finish, note results
  2. MODEL_NAME = "res_mlp"    -> change the line below, run again

Runs fine on CPU, but Colab GPU (if already enabled from the CNN runs)
will make it faster too. Expects Step 1 to have already been run.
"""

import os, json
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

# ─────────────────────────────────────────────────────────────
# 0. CONFIG
# ─────────────────────────────────────────────────────────────
MODEL_NAME = "wide_deep"     # <-- change to "res_mlp" for the second run

from google.colab import drive
drive.mount('/content/drive')

DRIVE_BASE = "/content/drive/MyDrive/BDLungNet"
OUTPUT_DIR = f"{DRIVE_BASE}/output"
os.makedirs(f"{OUTPUT_DIR}/models", exist_ok=True)
os.makedirs(f"{OUTPUT_DIR}/results", exist_ok=True)

# ─────────────────────────────────────────────────────────────
# 1. LOAD DATA FROM STEP 1
# ─────────────────────────────────────────────────────────────
X_train = np.load(f"{OUTPUT_DIR}/clinical/X_train.npy")
y_train = np.load(f"{OUTPUT_DIR}/clinical/y_train.npy")
X_val   = np.load(f"{OUTPUT_DIR}/clinical/X_val.npy")
y_val   = np.load(f"{OUTPUT_DIR}/clinical/y_val.npy")
X_test  = np.load(f"{OUTPUT_DIR}/clinical/X_test.npy")
y_test  = np.load(f"{OUTPUT_DIR}/clinical/y_test.npy")

with open(f"{OUTPUT_DIR}/reports/clinical_class_weights.json") as f:
    class_weight_dict = {int(k): v for k, v in json.load(f).items()}

n_features = X_train.shape[1]
print(f"Features: {n_features}  Train: {X_train.shape}  Val: {X_val.shape}  Test: {X_test.shape}")
print(f"Class weights: {class_weight_dict}")

# ─────────────────────────────────────────────────────────────
# 2. MODELS
# ─────────────────────────────────────────────────────────────
def build_wide_deep(n_features):
    inputs = keras.Input(shape=(n_features,))

    wide = layers.Dense(1, activation=None, name="wide_linear")(inputs)

    deep = layers.Dense(128, activation="relu")(inputs)
    deep = layers.BatchNormalization()(deep)
    deep = layers.Dropout(0.3)(deep)
    deep = layers.Dense(64, activation="relu")(deep)
    deep = layers.Dropout(0.3)(deep)
    deep = layers.Dense(64, activation="relu", name="fusion_feature")(deep)
    deep_out = layers.Dense(1, activation=None)(deep)

    combined = layers.Add()([wide, deep_out])
    outputs = layers.Activation("sigmoid")(combined)
    return keras.Model(inputs, outputs, name="BDLungNet_ANN_wide_deep")


def build_res_mlp(n_features):
    inputs = keras.Input(shape=(n_features,))
    x = layers.Dense(128, activation="relu")(inputs)
    x = layers.BatchNormalization()(x)

    def res_block(x, units):
        shortcut = x
        h = layers.Dense(units, activation="relu")(x)
        h = layers.BatchNormalization()(h)
        h = layers.Dropout(0.3)(h)
        h = layers.Dense(units, activation=None)(h)
        if shortcut.shape[-1] != units:
            shortcut = layers.Dense(units, activation=None)(shortcut)
        h = layers.Add()([h, shortcut])
        h = layers.Activation("relu")(h)
        return h

    x = res_block(x, 128)
    x = res_block(x, 64)
    x = layers.Dense(64, activation="relu", name="fusion_feature")(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)
    return keras.Model(inputs, outputs, name="BDLungNet_ANN_res_mlp")


BUILDERS = {"wide_deep": build_wide_deep, "res_mlp": build_res_mlp}
model = BUILDERS[MODEL_NAME](n_features)
model.summary()

# ─────────────────────────────────────────────────────────────
# 3. TRAIN
# ─────────────────────────────────────────────────────────────
model.compile(
    optimizer=keras.optimizers.Adam(1e-3),
    loss="binary_crossentropy",
    metrics=["accuracy", keras.metrics.AUC(name="auc")],
)

callbacks = [
    keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=15, restore_best_weights=True),
    keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=8),
]

model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=100, batch_size=64,
    class_weight=class_weight_dict,
    callbacks=callbacks, verbose=1,
)

# ─────────────────────────────────────────────────────────────
# 4. SAVE
# ─────────────────────────────────────────────────────────────
model_path = f"{OUTPUT_DIR}/models/ann_{MODEL_NAME}.keras"
model.save(model_path)
print(f"Saved model to {model_path}")

# ─────────────────────────────────────────────────────────────
# 5. EVALUATE
# ─────────────────────────────────────────────────────────────
y_pred_probs = model.predict(X_test).ravel()
y_pred = (y_pred_probs >= 0.5).astype(int)

print("\n=== TEST SET RESULTS:", MODEL_NAME, "===")
print(classification_report(y_test, y_pred, target_names=["Died", "Survived"]))
cm = confusion_matrix(y_test, y_pred)
print("Confusion matrix (rows=true, cols=pred):\n", cm)
auc = roc_auc_score(y_test, y_pred_probs)
print(f"AUC: {auc:.4f}")

results = {
    "model": MODEL_NAME,
    "auc": float(auc),
    "confusion_matrix": cm.tolist(),
    "classification_report": classification_report(
        y_test, y_pred, target_names=["Died", "Survived"], output_dict=True
    ),
}
with open(f"{OUTPUT_DIR}/results/ann_{MODEL_NAME}_results.json", "w") as f:
    json.dump(results, f, indent=2)

print(f"\nDONE. Results saved to {OUTPUT_DIR}/results/ann_{MODEL_NAME}_results.json")
print("Now set MODEL_NAME = 'res_mlp' (or 'wide_deep') at the top and re-run for the second ANN.")
