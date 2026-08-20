"""
dataset.py — Dataset ingestion and preprocessing for skin lesion classification.

Uses the HAM10000 dataset (ISIC 2018 / Kaggle):
  https://www.kaggle.com/datasets/kmader/skin-lesion-analysis-toward-melanoma-detection

Without Kaggle credentials, a synthetic fallback dataset is generated for
development and testing. Switch to full dataset by running:
    python dataset.py --download

Labels (7 classes):
    akiec  — Actinic Keratoses
    bcc    — Basal Cell Carcinoma
    bkl    — Benign Keratosis-like Lesions
    df     — Dermatofibroma
    mel    — Melanoma
    nv     — Melanocytic Nevi
    vasc   — Vascular Lesions
"""

import os
import json
import logging
import argparse
import zipfile
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from PIL import Image

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent.parent / "data"
SAMPLE_DIR = DATA_DIR / "sample"
ARTIFACTS_DIR = Path(__file__).parent.parent / "artifacts"

CLASS_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASS_NAMES)}
IMG_SIZE = (64, 64)  # Resized for fast CPU training; use 224x224 with GPU

# --------------------------------------------------------------------- #
# Synthetic dataset generation (fallback when Kaggle data not available) #
# --------------------------------------------------------------------- #

def _make_synthetic_image(label_idx: int, seed: int) -> np.ndarray:
    """Generate a synthetic 64x64 RGB patch that varies by class."""
    rng = np.random.default_rng(seed)
    base = np.zeros((64, 64, 3), dtype=np.uint8)
    hue_shift = label_idx * 36  # each class gets a distinct colour band
    base[:, :, 0] = np.clip(hue_shift + rng.integers(0, 60, (64, 64)), 0, 255)
    base[:, :, 1] = rng.integers(80, 200, (64, 64))
    base[:, :, 2] = rng.integers(80, 200, (64, 64))
    # Add some texture
    noise = rng.integers(-20, 20, (64, 64, 3))
    return np.clip(base.astype(int) + noise, 0, 255).astype(np.uint8)


def generate_synthetic_dataset(
    n_samples: int = 700,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns (X, y) with shape (n_samples, 64, 64, 3) and (n_samples,).
    Class distribution follows approximate HAM10000 proportions.
    """
    rng = np.random.default_rng(seed)
    # Approximate HAM10000 class frequencies
    weights = [0.033, 0.051, 0.110, 0.011, 0.113, 0.670, 0.014]
    counts = np.round(np.array(weights) * n_samples).astype(int)
    counts[-1] += n_samples - counts.sum()  # fix rounding

    X_list, y_list = [], []
    for cls_idx, cnt in enumerate(counts):
        for i in range(cnt):
            img = _make_synthetic_image(cls_idx, seed=cls_idx * 1000 + i)
            X_list.append(img)
            y_list.append(cls_idx)

    X = np.stack(X_list)
    y = np.array(y_list)
    shuffle_idx = rng.permutation(len(y))
    return X[shuffle_idx], y[shuffle_idx]


# ----------------------------------------------------------------- #
# Real dataset loading (HAM10000 from Kaggle)                       #
# ----------------------------------------------------------------- #

def load_ham10000(data_dir: Path) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load HAM10000 images + labels from extracted Kaggle zip.
    Expects:
        data_dir/HAM10000_metadata.csv
        data_dir/HAM10000_images_part_1/*.jpg
        data_dir/HAM10000_images_part_2/*.jpg   (optional)
    """
    meta_csv = data_dir / "HAM10000_metadata.csv"
    if not meta_csv.exists():
        raise FileNotFoundError(f"Metadata not found: {meta_csv}")

    df = pd.read_csv(meta_csv)
    logger.info("HAM10000 metadata: %d rows, columns: %s", len(df), list(df.columns))

    image_dirs = [
        data_dir / "HAM10000_images_part_1",
        data_dir / "HAM10000_images_part_2",
    ]

    X_list, y_list, skipped = [], [], 0
    for _, row in df.iterrows():
        img_id = row["image_id"]
        label = row["dx"]
        if label not in CLASS_TO_IDX:
            skipped += 1
            continue
        found = False
        for img_dir in image_dirs:
            p = img_dir / f"{img_id}.jpg"
            if p.exists():
                img = Image.open(p).convert("RGB").resize(IMG_SIZE, Image.BILINEAR)
                X_list.append(np.array(img, dtype=np.uint8))
                y_list.append(CLASS_TO_IDX[label])
                found = True
                break
        if not found:
            skipped += 1

    logger.info("Loaded %d images, skipped %d", len(X_list), skipped)
    return np.stack(X_list), np.array(y_list)


# ----------------------------------------------------------------- #
# Preprocessing                                                      #
# ----------------------------------------------------------------- #

def preprocess(X: np.ndarray) -> np.ndarray:
    """Normalise to [0, 1] float32."""
    return X.astype(np.float32) / 255.0


def flatten(X: np.ndarray) -> np.ndarray:
    """Flatten spatial dims for sklearn models: (N, H, W, C) → (N, H*W*C)."""
    return X.reshape(len(X), -1)


def train_val_test_split(
    X: np.ndarray,
    y: np.ndarray,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    seed: int = 42,
) -> Tuple:
    """Stratified split into train / val / test."""
    from sklearn.model_selection import train_test_split

    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=test_frac, stratify=y, random_state=seed
    )
    val_rel = val_frac / (1 - test_frac)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=val_rel, stratify=y_tmp, random_state=seed
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


# ----------------------------------------------------------------- #
# CLI entry point                                                    #
# ----------------------------------------------------------------- #

def _download_ham10000():
    """Print instructions for Kaggle download."""
    print(
        "\n=== HAM10000 Download Instructions ===\n"
        "1. Install Kaggle CLI:  pip install kaggle\n"
        "2. Place kaggle.json in ~/.kaggle/\n"
        "3. Run:\n"
        "   kaggle datasets download -d kmader/skin-lesion-analysis-toward-melanoma-detection\n"
        "   unzip skin-lesion-analysis*.zip -d health_ai/data/\n"
        "4. Re-run this script with --use-real\n"
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true", help="Print download instructions")
    parser.add_argument("--use-real", action="store_true", help="Load real HAM10000 dataset")
    parser.add_argument("--n-samples", type=int, default=700)
    args = parser.parse_args()

    if args.download:
        _download_ham10000()
    elif args.use_real:
        X, y = load_ham10000(DATA_DIR)
        print(f"Loaded real data: X={X.shape}, y={y.shape}")
    else:
        X, y = generate_synthetic_dataset(n_samples=args.n_samples)
        print(f"Generated synthetic data: X={X.shape}, y={y.shape}")
        print(f"Class distribution: { {CLASS_NAMES[i]: int((y==i).sum()) for i in range(len(CLASS_NAMES))} }")
