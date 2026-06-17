"""
STEP 1 — PREPARE DATASET
========================
This script:
- Takes the Roboflow folder structure (open pads / wrapped pad)
- Merges both pad classes into a single "PAD" class
- Adds a "NO_PAD" class (you need to supply some non-pad images, see below)
- Creates a clean train/val/test split (80/10/10)
- Saves everything into a new folder: dataset_binary/

HOW TO RUN:
    python step1_prepare_dataset.py

FOLDER STRUCTURE EXPECTED:
    sanitary pad dataset/
        train/
            open pads/      ← jpg images
            wrapped pad /   ← jpg images
        valid/
            open pads/
            wrapped pad /py -3.11 4S.py
        test/
            open pads/
            wrapped pad /

NOTE ON NO_PAD IMAGES:
    You need some "not a pad" images for the model to learn the negative class.
    Options:
    - Take 50-100 photos of random objects (floor, table, bottles, clothes, etc.)
    - Place them in a folder called: no_pad_images/
    - This script will handle the rest.
    - If you don't have them yet, comment out the NO_PAD section below.
"""

import os
import shutil
import random
from pathlib import Path

# ── CONFIG ─────────────────────────────────────────────────────────────────
SOURCE_DIR   = "sanitary pad dataset"   # your Roboflow dataset folder
OUTPUT_DIR   = "dataset_binary"         # output folder this script creates
NO_PAD_DIR   = "no_pad_images"          # folder with your non-pad images (optional)

TRAIN_RATIO  = 0.80
VAL_RATIO    = 0.10
TEST_RATIO   = 0.10
SEED         = 42
# ───────────────────────────────────────────────────────────────────────────

random.seed(SEED)

def collect_all_images(source_dir):
    """Collect all jpg/png images from all subfolders."""
    images = []
    for root, _, files in os.walk(source_dir):
        for f in files:
            if f.lower().endswith(('.jpg', '.jpeg', '.png')):
                images.append(os.path.join(root, f))
    return images

def split_and_copy(images, class_name, output_dir):
    """Split image list into train/val/test and copy to output folder."""
    random.shuffle(images)
    n = len(images)
    train_end = int(n * TRAIN_RATIO)
    val_end   = int(n * (TRAIN_RATIO + VAL_RATIO))

    splits = {
        "train": images[:train_end],
        "val":   images[train_end:val_end],
        "test":  images[val_end:]
    }

    for split, files in splits.items():
        dest = Path(output_dir) / split / class_name
        dest.mkdir(parents=True, exist_ok=True)
        for src in files:
            shutil.copy2(src, dest / Path(src).name)
        print(f"  [{split:5}] {class_name}: {len(files)} images → {dest}")

    return {k: len(v) for k, v in splits.items()}

print("=" * 55)
print("  STEP 1 — BINARY DATASET PREPARATION")
print("=" * 55)

# ── PAD IMAGES (merge open + wrapped) ──────────────────────────────────────
print("\n📁 Collecting PAD images (open + wrapped)...")
pad_images = collect_all_images(SOURCE_DIR)
print(f"   Found {len(pad_images)} total pad images")

print("\n📂 Splitting and copying PAD images...")
pad_counts = split_and_copy(pad_images, "PAD", OUTPUT_DIR)

# ── NO_PAD IMAGES ──────────────────────────────────────────────────────────
if os.path.exists(NO_PAD_DIR):
    print(f"\n📁 Collecting NO_PAD images from '{NO_PAD_DIR}'...")
    no_pad_images = collect_all_images(NO_PAD_DIR)
    print(f"   Found {len(no_pad_images)} no-pad images")

    print("\n📂 Splitting and copying NO_PAD images...")
    nopad_counts = split_and_copy(no_pad_images, "NO_PAD", OUTPUT_DIR)
else:
    print(f"\n⚠️  '{NO_PAD_DIR}' folder not found.")
    print("   Skipping NO_PAD class for now.")
    print("   Add a 'no_pad_images/' folder with random object photos and re-run.")
    nopad_counts = {"train": 0, "val": 0, "test": 0}

# ── SUMMARY ────────────────────────────────────────────────────────────────
print("\n" + "=" * 55)
print("  DATASET READY ✅")
print("=" * 55)
print(f"\n  Output folder: {OUTPUT_DIR}/")
print(f"\n  {'Split':<8} {'PAD':>8} {'NO_PAD':>8} {'Total':>8}")
print(f"  {'-'*35}")
for split in ['train', 'val', 'test']:
    p  = pad_counts.get(split, 0)
    np = nopad_counts.get(split, 0)
    print(f"  {split:<8} {p:>8} {np:>8} {p+np:>8}")

print("\n  Next → run: python step2_train.py")