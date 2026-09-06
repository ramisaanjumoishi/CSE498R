"""
BDLungNet — Step 3a: CNN Training (EfficientNetB0 or DenseNet121)  [FIXED]
=============================================================================
FIX vs the previous version: images are now loaded as RAW pixel values in
[0, 255] instead of pre-divided by 255. Each backbone applies its OWN
correct preprocessing (Keras's built-in preprocess_input for that model)
right inside the model graph:

  - EfficientNetB0 has its own internal Rescaling(1/255) layer baked in —
    it expects [0,255] input. Feeding it already-normalized [0,1] input
    (the old bug) meant it divided by 255 a SECOND time, collapsing every
    image to near-zero values. That's why the previous EfficientNet run
    predicted "Benign" for every single test image (100% collapse, AUC
    ~0.50) — the network was never seeing real image content.
  - DenseNet121's preprocess_input scales to [0,1] AND normalizes by
    ImageNet mean/std per channel. The old pipeline only did the [0,1]
    part, so DenseNet was training on technically-valid but shifted
    input. It still worked reasonably (81% accuracy) because of its
    internal BatchNorm layers, but proper normalization should help,
    especially on the weaker Benign class.

Run this script TWICE tonight (same as before):
  1. MODEL_NAME = "efficientnet"  -> run
  2. MODEL_NAME = "densenet"      -> change the line below, run again

Both previous result files should be treated as invalid/superseded —
re-run both models with this version.
"""

import os, json, zipfile
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from PIL import Image

# ─────────────────────────────────────────────────────────────
# 0. CONFIG
# ─────────────────────────────────────────────────────────────
MODEL_NAME = "efficientnet"     # <-- change to "densenet" for the second run

from google.colab import drive
drive.mount('/content/drive')

DRIVE_BASE   = "/content/drive/MyDrive/BDLungNet"
OUTPUT_DIR   = f"{DRIVE_BASE}/output"
LOCAL_CT_DIR = "/content/Dataset"
ZIP_PATH     = f"{DRIVE_BASE}/Dataset.zip"
IMG_SIZE     = 224
BATCH_SIZE   = 32

os.makedirs(f"{OUTPUT_DIR}/models", exist_ok=True)
os.makedirs(f"{OUTPUT_DIR}/results", exist_ok=True)

if not os.path.exists(LOCAL_CT_DIR):
    print("Local Dataset/ missing (fresh runtime) — re-unzipping from Drive...")
    with zipfile.ZipFile(ZIP_PATH, 'r') as z:
        z.extractall("/content")

# ─────────────────────────────────────────────────────────────
# 1. LOAD SPLITS FROM STEP 1
# ─────────────────────────────────────────────────────────────
train_paths = np.load(f"{OUTPUT_DIR}/image_splits/train_paths.npy", allow_pickle=True)
train_labels = np.load(f"{OUTPUT_DIR}/image_splits/train_labels.npy", allow_pickle=True)
val_paths = np.load(f"{OUTPUT_DIR}/image_splits/val_paths.npy", allow_pickle=True)
val_labels = np.load(f"{OUTPUT_DIR}/image_splits/val_labels.npy", allow_pickle=True)
test_paths = np.load(f"{OUTPUT_DIR}/image_splits/test_paths.npy", allow_pickle=True)
test_labels = np.load(f"{OUTPUT_DIR}/image_splits/test_labels.npy", allow_pickle=True)
label_map = np.load(f"{OUTPUT_DIR}/image_splits/label_map.npy", allow_pickle=True).item()
inv_label_map = {v: k for k, v in label_map.items()}
with open(f"{OUTPUT_DIR}/reports/image_class_weights.json") as f:
    class_weight_dict = {int(k): v for k, v in json.load(f).items()}

print(f"Train: {len(train_paths)}  Val: {len(val_paths)}  Test: {len(test_paths)}")
print(f"Label map: {label_map}")
print(f"Class weights: {class_weight_dict}")

y_train = np.array([label_map[l] for l in train_labels])
y_val   = np.array([label_map[l] for l in val_labels])
y_test  = np.array([label_map[l] for l in test_labels])

# ─────────────────────────────────────────────────────────────
# 2. tf.data PIPELINE — RAW [0,255] pixels now, no /255 here.
#    Model-specific normalization happens inside the model (Section 3).
# ─────────────────────────────────────────────────────────────
def _load_image(path):
    path = path.numpy().decode("utf-8")
    img = Image.open(path).convert("L").resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)
    arr = np.asarray(img, dtype=np.float32)          # raw [0, 255], NOT normalized
    arr = np.stack([arr, arr, arr], axis=-1)          # (224,224,3)
    return arr

def load_image_tf(path, label):
    img = tf.py_function(_load_image, [path], tf.float32)
    img.set_shape((IMG_SIZE, IMG_SIZE, 3))
    return img, label

def make_dataset(paths, labels, training):
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(len(paths), seed=42)
    ds = ds.map(load_image_tf, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(BATCH_SIZE)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds

train_ds = make_dataset(train_paths, y_train, training=True)
val_ds   = make_dataset(val_paths, y_val, training=False)
test_ds  = make_dataset(test_paths, y_test, training=False)

# ─────────────────────────────────────────────────────────────
# 3. MODEL — augmentation (on [0,255]) + backbone-specific preprocess
#    + backbone + shared head
# ─────────────────────────────────────────────────────────────
augment = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(15 / 360),
    layers.RandomBrightness(0.2, value_range=(0, 255)),
    layers.RandomZoom(0.1),
], name="augmentation")

def build_backbone_and_preprocess(name):
    if name == "efficientnet":
        base = keras.applications.EfficientNetB0(
            include_top=False, weights="imagenet", input_shape=(IMG_SIZE, IMG_SIZE, 3)
        )
        # EfficientNet expects [0,255] input directly — it rescales internally.
        # preprocess_input here is effectively a pass-through; kept for clarity
        # and so the pattern is identical across both branches.
        preprocess_fn = keras.applications.efficientnet.preprocess_input
    elif name == "densenet":
        base = keras.applications.DenseNet121(
            include_top=False, weights="imagenet", input_shape=(IMG_SIZE, IMG_SIZE, 3)
        )
        # DenseNet expects [0,255] input; preprocess_input scales to [0,1]
        # AND normalizes by ImageNet mean/std per channel.
        preprocess_fn = keras.applications.densenet.preprocess_input
    else:
        raise ValueError(f"Unknown MODEL_NAME: {name}")
    return base, preprocess_fn

base_model, preprocess_fn = build_backbone_and_preprocess(MODEL_NAME)
base_model.trainable = False   # Phase A: freeze entire backbone first

inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
x = augment(inputs)
x = layers.Lambda(preprocess_fn, name="model_specific_preprocess")(x)
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dense(512, activation="relu")(x)
x = layers.Dropout(0.4)(x)
x = layers.Dense(128, activation="relu", name="fusion_feature")(x)   # feature vector for later fusion
outputs = layers.Dense(3, activation="softmax")(x)

model = keras.Model(inputs, outputs, name=f"BDLungNet_CNN_{MODEL_NAME}")
model.summary()

# ─────────────────────────────────────────────────────────────
# 4. PHASE A — train the new head only (backbone frozen), a few epochs
# ─────────────────────────────────────────────────────────────
model.compile(
    optimizer=keras.optimizers.Adam(1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
print("\n--- PHASE A: training head, backbone frozen ---")
model.fit(
    train_ds, validation_data=val_ds, epochs=5,
    class_weight=class_weight_dict, verbose=1,
)

# ─────────────────────────────────────────────────────────────
# 5. PHASE B — unfreeze the backbone's last block, fine-tune everything
# ─────────────────────────────────────────────────────────────
base_model.trainable = True
for layer in base_model.layers[:-30]:   # keep the earlier ~90% frozen
    layer.trainable = False

model.compile(
    optimizer=keras.optimizers.Adam(1e-5),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

callbacks = [
    keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True),
    keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3),
]

print("\n--- PHASE B: fine-tuning backbone's last block ---")
model.fit(
    train_ds, validation_data=val_ds, epochs=20,
    class_weight=class_weight_dict, callbacks=callbacks, verbose=1,
)

# ─────────────────────────────────────────────────────────────
# 6. SAVE MODEL
# ─────────────────────────────────────────────────────────────
model_path = f"{OUTPUT_DIR}/models/cnn_{MODEL_NAME}.keras"
model.save(model_path)
print(f"Saved model to {model_path}")

# ─────────────────────────────────────────────────────────────
# 7. EVALUATE ON TEST SET
# ─────────────────────────────────────────────────────────────
y_pred_probs = model.predict(test_ds)
y_pred = np.argmax(y_pred_probs, axis=1)

print("\n=== TEST SET RESULTS:", MODEL_NAME, "===")
print(classification_report(y_test, y_pred, target_names=[inv_label_map[i] for i in range(3)]))
cm = confusion_matrix(y_test, y_pred)
print("Confusion matrix (rows=true, cols=pred):\n", cm)

try:
    auc = roc_auc_score(tf.one_hot(y_test, 3).numpy(), y_pred_probs, multi_class="ovr")
    print(f"AUC (OvR): {auc:.4f}")
except Exception as e:
    print("AUC calc skipped:", e)
    auc = None

results = {
    "model": MODEL_NAME,
    "auc_ovr": auc,
    "confusion_matrix": cm.tolist(),
    "classification_report": classification_report(
        y_test, y_pred, target_names=[inv_label_map[i] for i in range(3)], output_dict=True
    ),
}
with open(f"{OUTPUT_DIR}/results/cnn_{MODEL_NAME}_results.json", "w") as f:
    json.dump(results, f, indent=2)

print(f"\nDONE. Results saved to {OUTPUT_DIR}/results/cnn_{MODEL_NAME}_results.json")
print("Now set MODEL_NAME = 'densenet' (or 'efficientnet') at the top and re-run for the second CNN.")
