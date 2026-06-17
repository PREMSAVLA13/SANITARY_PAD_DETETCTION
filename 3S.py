"""
STEP 3 — EVALUATE THE MODEL
============================
Loads best_model.keras and runs full evaluation:
- Confusion matrix
- Precision, Recall, F1-score
- Per-image predictions on test set

HOW TO RUN:
    python step3_evaluate.py

REQUIRES:
    pip install scikit-learn seaborn
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve
)

# ── CONFIG ─────────────────────────────────────────────────────────────────
DATA_DIR   = "dataset_binary"
MODEL_PATH = "best_model.keras"
IMG_SIZE   = (224, 224)
BATCH_SIZE = 16
THRESHOLD  = 0.5       # probability above this = PAD detected
# ───────────────────────────────────────────────────────────────────────────

print("=" * 55)
print("  STEP 3 — MODEL EVALUATION")
print("=" * 55)

# ── LOAD MODEL ─────────────────────────────────────────────────────────────
model = tf.keras.models.load_model(MODEL_PATH)
print(f"\n  Loaded: {MODEL_PATH}")

# ── LOAD CLASS NAMES ───────────────────────────────────────────────────────
class_names = {}
if os.path.exists("class_names.txt"):
    with open("class_names.txt") as f:
        for line in f:
            idx, name = line.strip().split(":")
            class_names[int(idx)] = name
else:
    class_names = {0: "Class 0", 1: "Class 1"}

print(f"  Classes: {class_names}")

# ── LOAD TEST DATA ─────────────────────────────────────────────────────────
test_datagen = ImageDataGenerator(rescale=1./255)
test_gen = test_datagen.flow_from_directory(
    os.path.join(DATA_DIR, "test"),
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary',
    shuffle=False
)

# ── GET PREDICTIONS ────────────────────────────────────────────────────────
print("\n  Running predictions on test set...")
probs      = model.predict(test_gen, verbose=0).flatten()
y_pred     = (probs >= THRESHOLD).astype(int)
y_true     = test_gen.classes

# ── METRICS ────────────────────────────────────────────────────────────────
labels = [class_names[i] for i in sorted(class_names.keys())]

print("\n" + "=" * 55)
print("  CLASSIFICATION REPORT")
print("=" * 55)
print(classification_report(y_true, y_pred, target_names=labels))

# AUC
if len(np.unique(y_true)) > 1:
    auc = roc_auc_score(y_true, probs)
    print(f"  ROC-AUC Score: {auc:.4f}")

# ── CONFUSION MATRIX PLOT ──────────────────────────────────────────────────
cm = confusion_matrix(y_true, y_pred)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Confusion matrix
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=labels, yticklabels=labels, ax=axes[0])
axes[0].set_title('Confusion Matrix', fontsize=13)
axes[0].set_ylabel('True Label')
axes[0].set_xlabel('Predicted Label')

# ROC Curve
if len(np.unique(y_true)) > 1:
    fpr, tpr, _ = roc_curve(y_true, probs)
    axes[1].plot(fpr, tpr, 'b-', linewidth=2, label=f'AUC = {auc:.3f}')
    axes[1].plot([0, 1], [0, 1], 'k--', alpha=0.5)
    axes[1].set_xlabel('False Positive Rate')
    axes[1].set_ylabel('True Positive Rate')
    axes[1].set_title('ROC Curve', fontsize=13)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("evaluation_results.png", dpi=150)
print("\n  Evaluation plots saved: evaluation_results.png")

# ── PER-IMAGE RESULTS ─────────────────────────────────────────────────────
print("\n  Sample predictions (first 10 test images):")
print(f"  {'File':<50} {'True':>10} {'Pred':>10} {'Confidence':>12}")
print(f"  {'-'*85}")
for i, fpath in enumerate(test_gen.filenames[:10]):
    true_label = class_names[int(y_true[i])]
    pred_label = class_names[int(y_pred[i])]
    conf       = probs[i] if y_pred[i] == 1 else 1 - probs[i]
    match      = "✅" if y_true[i] == y_pred[i] else "❌"
    print(f"  {match} {os.path.basename(fpath):<48} {true_label:>10} {pred_label:>10} {conf*100:>10.1f}%")

print("\n  Next → run: python step4_camera.py")