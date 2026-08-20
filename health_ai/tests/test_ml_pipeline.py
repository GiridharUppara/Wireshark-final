"""
test_ml_pipeline.py — Unit tests for dataset, model, and inference modules.
"""

import io
import numpy as np
import pytest
from PIL import Image


# ------------------------------------------------------------------ #
# Dataset tests                                                       #
# ------------------------------------------------------------------ #

class TestDataset:
    def test_synthetic_shape(self):
        from health_ai.ml_pipeline.dataset import generate_synthetic_dataset
        X, y = generate_synthetic_dataset(n_samples=100, seed=0)
        assert X.shape == (100, 64, 64, 3)
        assert y.shape == (100,)

    def test_synthetic_classes(self):
        from health_ai.ml_pipeline.dataset import generate_synthetic_dataset, CLASS_NAMES
        X, y = generate_synthetic_dataset(n_samples=700, seed=42)
        unique = set(y.tolist())
        assert unique == set(range(len(CLASS_NAMES))), "All classes should be present"

    def test_preprocess_range(self):
        from health_ai.ml_pipeline.dataset import generate_synthetic_dataset, preprocess
        X, _ = generate_synthetic_dataset(n_samples=50)
        X_norm = preprocess(X)
        assert X_norm.min() >= 0.0
        assert X_norm.max() <= 1.0
        assert X_norm.dtype == np.float32

    def test_flatten(self):
        from health_ai.ml_pipeline.dataset import generate_synthetic_dataset, preprocess, flatten
        X, _ = generate_synthetic_dataset(n_samples=10)
        X_flat = flatten(preprocess(X))
        assert X_flat.shape == (10, 64 * 64 * 3)

    def test_split_sizes(self):
        from health_ai.ml_pipeline.dataset import generate_synthetic_dataset, train_val_test_split, flatten, preprocess
        X, y = generate_synthetic_dataset(n_samples=200)
        Xf = flatten(preprocess(X))
        Xtr, Xv, Xte, ytr, yv, yte = train_val_test_split(Xf, y, val_frac=0.15, test_frac=0.15)
        assert len(Xtr) + len(Xv) + len(Xte) == 200
        assert len(Xtr) > len(Xv)
        assert len(Xtr) > len(Xte)

    def test_split_no_leakage(self):
        """Ensure indices are disjoint."""
        from health_ai.ml_pipeline.dataset import generate_synthetic_dataset, train_val_test_split, flatten, preprocess
        X, y = generate_synthetic_dataset(n_samples=500)  # enough for all 7 classes to have >=2 members
        Xf = flatten(preprocess(X))
        Xtr, Xv, Xte, *_ = train_val_test_split(Xf, y)
        # Compare first rows as fingerprints
        tr_set = {tuple(r[:5].tolist()) for r in Xtr}
        val_set = {tuple(r[:5].tolist()) for r in Xv}
        te_set  = {tuple(r[:5].tolist()) for r in Xte}
        assert len(tr_set & val_set) == 0
        assert len(tr_set & te_set) == 0


# ------------------------------------------------------------------ #
# Model tests                                                         #
# ------------------------------------------------------------------ #

class TestModel:
    def test_build_rf(self):
        from health_ai.ml_pipeline.model import build_rf_model
        m = build_rf_model(n_estimators=10)
        assert m is not None

    def test_rf_fit_predict(self):
        from health_ai.ml_pipeline.model import build_rf_model
        from health_ai.ml_pipeline.dataset import generate_synthetic_dataset, preprocess, flatten
        X, y = generate_synthetic_dataset(n_samples=200)
        Xf = flatten(preprocess(X))
        m = build_rf_model(n_estimators=10)
        m.fit(Xf[:160], y[:160])
        preds = m.predict(Xf[160:])
        assert len(preds) == 40
        probs = m.predict_proba(Xf[160:])
        assert probs.shape == (40, 7)
        assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)

    def test_save_load(self, tmp_path):
        from health_ai.ml_pipeline.model import build_rf_model, save_model, load_model
        from health_ai.ml_pipeline.dataset import generate_synthetic_dataset, preprocess, flatten
        X, y = generate_synthetic_dataset(n_samples=100)
        Xf = flatten(preprocess(X))
        m = build_rf_model(n_estimators=5)
        m.fit(Xf, y)
        path = tmp_path / "test_model.pkl"
        save_model(m, path)
        m2 = load_model(path)
        np.testing.assert_array_equal(m.predict(Xf[:5]), m2.predict(Xf[:5]))


# ------------------------------------------------------------------ #
# Inference tests                                                     #
# ------------------------------------------------------------------ #

def _make_pil_image(w=64, h=64, color=(100, 150, 200)):
    img = Image.new("RGB", (w, h), color=color)
    return img


class TestInference:
    def test_preprocess_pil_shape(self):
        from health_ai.ml_pipeline.inference import preprocess_pil
        img = _make_pil_image()
        arr = preprocess_pil(img)
        assert arr.shape == (1, 64 * 64 * 3)

    def test_preprocess_pil_range(self):
        from health_ai.ml_pipeline.inference import preprocess_pil
        img = _make_pil_image(color=(255, 0, 0))
        arr = preprocess_pil(img)
        assert arr.max() <= 1.0

    def test_predict_image_e2e(self, tmp_path):
        """Train a tiny model, save it, then run predict_image."""
        import health_ai.ml_pipeline.inference as inf_mod
        from health_ai.ml_pipeline.model import build_rf_model, save_model
        from health_ai.ml_pipeline.dataset import generate_synthetic_dataset, preprocess, flatten

        X, y = generate_synthetic_dataset(n_samples=200)
        Xf = flatten(preprocess(X))
        m = build_rf_model(n_estimators=5)
        m.fit(Xf, y)

        model_path = tmp_path / "model.pkl"
        save_model(m, model_path)

        # Patch global model path and singleton
        orig_path = inf_mod.MODEL_PATH
        inf_mod.MODEL_PATH = model_path
        inf_mod._model = None  # reset singleton

        try:
            img = _make_pil_image()
            result = inf_mod.predict_image(img)
            from health_ai.ml_pipeline.dataset import CLASS_NAMES
            assert result.predicted_class in CLASS_NAMES
            assert 0.0 <= result.confidence <= 1.0
            assert result.latency_ms >= 0
            assert len(result.top3) == 3
        finally:
            inf_mod.MODEL_PATH = orig_path
            inf_mod._model = None
