"""
inference.py — Single-image inference pipeline used by the backend.

Loads the trained model once at module import (lazy singleton) and exposes:
    predict_image(pil_image) -> InferenceResult
"""

import time
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

from health_ai.ml_pipeline.dataset import CLASS_NAMES, IMG_SIZE
from health_ai.ml_pipeline.model import load_model, MODEL_PATH

logger = logging.getLogger(__name__)

_model = None  # lazy singleton


def _get_model():
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise RuntimeError(
                f"Model not found at {MODEL_PATH}. "
                "Run: python -m health_ai.ml_pipeline.train"
            )
        _model = load_model(MODEL_PATH)
    return _model


@dataclass
class InferenceResult:
    predicted_class: str
    confidence: float
    probabilities: dict  # class_name -> probability
    latency_ms: float
    top3: list = field(default_factory=list)


def preprocess_pil(image: Image.Image) -> np.ndarray:
    """Resize, convert to RGB, normalise, flatten."""
    img = image.convert("RGB").resize(IMG_SIZE, Image.BILINEAR)
    arr = np.array(img, dtype=np.float32) / 255.0
    return arr.flatten().reshape(1, -1)


def predict_image(image: Image.Image) -> InferenceResult:
    model = _get_model()
    t0 = time.perf_counter()
    X = preprocess_pil(image)
    probs = model.predict_proba(X)[0]
    latency_ms = (time.perf_counter() - t0) * 1000

    pred_idx = int(np.argmax(probs))
    pred_class = CLASS_NAMES[pred_idx]
    confidence = float(probs[pred_idx])

    probs_dict = {cls: round(float(p), 4) for cls, p in zip(CLASS_NAMES, probs)}

    sorted_classes = sorted(probs_dict.items(), key=lambda x: x[1], reverse=True)
    top3 = [{"class": c, "probability": p} for c, p in sorted_classes[:3]]

    return InferenceResult(
        predicted_class=pred_class,
        confidence=confidence,
        probabilities=probs_dict,
        latency_ms=round(latency_ms, 3),
        top3=top3,
    )


def reload_model():
    """Force reload model from disk (useful after retraining)."""
    global _model
    _model = None
    return _get_model()
