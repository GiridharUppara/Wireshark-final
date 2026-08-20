"""
model.py — Skin lesion classifier.

Architecture: Random Forest (fast, CPU-friendly baseline) + optional
              MobileNetV2-style CNN via torchvision (GPU/MPS optional).

The sklearn RF baseline is the default for demo purposes — it runs in
seconds on CPU and still achieves meaningful metrics on the synthetic
and real datasets. The CNN path is enabled by setting USE_CNN=true
in the environment or passing --model cnn to train.py.
"""

import os
import pickle
import logging
from pathlib import Path
from typing import Tuple

import numpy as np

logger = logging.getLogger(__name__)

MODEL_PATH = Path(__file__).parent.parent / "artifacts" / "model.pkl"
USE_CNN = os.environ.get("USE_CNN", "false").lower() == "true"


# ------------------------------------------------------------------ #
# Sklearn Random Forest baseline                                     #
# ------------------------------------------------------------------ #

def build_rf_model(n_estimators: int = 150, n_jobs: int = -1):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline

    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=20,
            min_samples_split=4,
            class_weight="balanced",
            random_state=42,
            n_jobs=n_jobs,
        )),
    ])


# ------------------------------------------------------------------ #
# CNN via torchvision (optional)                                     #
# ------------------------------------------------------------------ #

def build_cnn_model(num_classes: int = 7):
    """Returns a torchvision MobileNetV2 adapted for num_classes."""
    try:
        import torch
        import torch.nn as nn
        import torchvision.models as models

        model = models.mobilenet_v2(weights=None)
        model.classifier[1] = nn.Linear(model.last_channel, num_classes)
        return model
    except ImportError:
        raise ImportError("Install torch + torchvision for CNN: pip install torch torchvision")


# ------------------------------------------------------------------ #
# Save / load                                                        #
# ------------------------------------------------------------------ #

def save_model(model, path: Path = MODEL_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(model, f)
    logger.info("Model saved to %s", path)


def load_model(path: Path = MODEL_PATH):
    with open(path, "rb") as f:
        model = pickle.load(f)
    logger.info("Model loaded from %s", path)
    return model


# ------------------------------------------------------------------ #
# Inference helper (used by backend)                                #
# ------------------------------------------------------------------ #

def predict_proba(model, X_flat: np.ndarray) -> np.ndarray:
    """Return class probabilities (N, num_classes)."""
    return model.predict_proba(X_flat)


def predict(model, X_flat: np.ndarray) -> np.ndarray:
    """Return predicted class indices (N,)."""
    return model.predict(X_flat)
