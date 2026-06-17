"""
STEP 2 — TRAIN THE MODEL
========================
Uses MobileNetV2 (pretrained on ImageNet) with transfer learning.
Trains a binary classifier: PAD vs NO_PAD.

HOW TO RUN:
    pip install tensorflow pillow matplotlib
    python step2_train.py

OUTPUT:
    best_model.keras       ← best weights during training (use this)
    final_model.keras      ← weights after all epochs
    training_history.png   ← accuracy & loss curves
    class_names.txt        ← class index mapping
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras import layers, Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau

# ── CONFIG ─────────────────────────────────────────────────────────────────
DATA_DIR    = "dataset_binary"   # output from step1
IMG_SIZE    = (224, 224)
BATCH_SIZE  = 16
EPOCHS      = 30                 # EarlyStopping will stop sooner if needed
SEED        = 42
# ───────────────────────────────────────────────────────────────────────────

print("=" * 55)
print("  STEP 2 — TRAINING BINARY PAD CLASSIFIER")
print("=" * 55)

# ── CHECK GPU ──────────────────────────────────────────────────────────────
gpus = tf.config.list_physical_devices('GPU')
print(f"\n  GPU available: {'YES ✅ ' + gpus[0].name if gpus else 'NO — training on CPU (slower)'}")

# ── DATA GENERATORS ────────────────────────────────────────────────────────
# Training: with augmentation
train_datagen = ImageDataGenerator(
    rescale=1./255,
    horizontal_flip=True,
    rotation_range=15,
    brightness_range=[0.8, 1.2],
    zoom_range=0.1,
    width_shift_range=0.1,
    height_shift_range=0.1,
)

# Val/Test: NO augmentation, just rescale
val_datagen = ImageDataGenerator(rescale=1./255)

train_gen = train_datagen.flow_from_directory(
    os.path.join(DATA_DIR, "train"),
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary',        # binary = single output neuron (0 or 1)
    seed=SEED,
    shuffle=True
)

val_gen = val_datagen.flow_from_directory(
    os.path.join(DATA_DIR, "val"),
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary',
    seed=SEED,
    shuffle=False
)

test_gen = val_datagen.flow_from_directory(
    os.path.join(DATA_DIR, "test"),
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary',
    seed=SEED,
    shuffle=False
)

# Save class mapping so inference knows which index = PAD
class_names = {v: k for k, v in train_gen.class_indices.items()}
with open("class_names.txt", "w") as f:
    for idx, name in class_names.items():
        f.write(f"{idx}:{name}\n")

print(f"\n  Classes detected: {train_gen.class_indices}")
print(f"  Training images : {train_gen.samples}")
print(f"  Validation imgs : {val_gen.samples}")
print(f"  Test images     : {test_gen.samples}")

# ── BUILD MODEL ────────────────────────────────────────────────────────────
print("\n  Building MobileNetV2 model...")

base_model = MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,          # remove ImageNet classification head
    weights='imagenet'          # use pretrained weights
)
base_model.trainable = False    # freeze all pretrained layers first

# Add custom classification head
x      = base_model.output
x      = layers.GlobalAveragePooling2D()(x)
x      = layers.Dense(128, activation='relu')(x)
x      = layers.Dropout(0.3)(x)         # prevent overfitting
output = layers.Dense(1, activation='sigmoid')(x)   # binary output

model = Model(inputs=base_model.input, outputs=output)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

print(f"  Total params    : {model.count_params():,}")
print(f"  Trainable params: {sum([tf.size(w).numpy() for w in model.trainable_weights]):,}")

# ── CALLBACKS ──────────────────────────────────────────────────────────────
callbacks = [
    ModelCheckpoint(
        "best_model.keras",
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    ),
    EarlyStopping(
        monitor='val_accuracy',
        patience=7,             # stop if no improvement for 7 epochs
        restore_best_weights=True,
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,             # halve LR on plateau
        patience=3,
        min_lr=1e-6,
        verbose=1
    )
]

# ── PHASE 1: TRAIN ONLY THE HEAD ───────────────────────────────────────────
print("\n  ── PHASE 1: Training classification head (base frozen)...")
history1 = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=EPOCHS,
    callbacks=callbacks,
    verbose=1
)

# ── PHASE 2: FINE-TUNE TOP LAYERS OF BASE ──────────────────────────────────
print("\n  ── PHASE 2: Fine-tuning top 30 layers of MobileNetV2...")
base_model.trainable = True

# Freeze everything except the last 30 layers
for layer in base_model.layers[:-30]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),  # much lower LR
    loss='binary_crossentropy',
    metrics=['accuracy']
)

history2 = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=15,
    callbacks=callbacks,
    verbose=1
)

# ── SAVE FINAL MODEL ───────────────────────────────────────────────────────
model.save("final_model.keras")
print("\n  Models saved: best_model.keras, final_model.keras")

# ── EVALUATE ON TEST SET ───────────────────────────────────────────────────
print("\n  ── EVALUATING ON TEST SET...")
best_model = tf.keras.models.load_model("best_model.keras")
loss, acc = best_model.evaluate(test_gen, verbose=0)
print(f"\n  Test Accuracy : {acc*100:.2f}%")
print(f"  Test Loss     : {loss:.4f}")

# ── PLOT TRAINING CURVES ───────────────────────────────────────────────────
def combine_histories(h1, h2):
    combined = {}
    for key in h1.history:
        combined[key] = h1.history[key] + h2.history[key]
    return combined

hist = combine_histories(history1, history2)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
fig.suptitle("Training Results — Sanitary Pad Classifier", fontsize=13)

ax1.plot(hist['accuracy'],     label='Train Accuracy')
ax1.plot(hist['val_accuracy'], label='Val Accuracy')
ax1.set_title('Accuracy')
ax1.set_xlabel('Epoch')
ax1.legend()
ax1.grid(True, alpha=0.3)

ax2.plot(hist['loss'],     label='Train Loss')
ax2.plot(hist['val_loss'], label='Val Loss')
ax2.set_title('Loss')
ax2.set_xlabel('Epoch')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("training_history.png", dpi=150)
print("  Training curve saved: training_history.png")
print("\n  Next → run: python step3_evaluate.py")