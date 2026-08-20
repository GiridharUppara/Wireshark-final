"""
test_backend.py — Backend API tests using FastAPI TestClient.

Tests the /health, /api/predict, /api/analyze, /api/metrics endpoints
with a real but tiny trained model so tests are fully self-contained.
"""

import io
import json
import pickle
import numpy as np
import pytest
from pathlib import Path
from PIL import Image
from fastapi.testclient import TestClient


# ------------------------------------------------------------------ #
# Fixtures                                                            #
# ------------------------------------------------------------------ #

@pytest.fixture(scope="session")
def tiny_model(tmp_path_factory):
    """Train a tiny model, save it, and return its path."""
    from health_ai.ml_pipeline.model import build_rf_model, save_model
    from health_ai.ml_pipeline.dataset import generate_synthetic_dataset, preprocess, flatten

    X, y = generate_synthetic_dataset(n_samples=200)
    Xf = flatten(preprocess(X))
    m = build_rf_model(n_estimators=5)
    m.fit(Xf, y)

    path = tmp_path_factory.mktemp("model") / "model.pkl"
    save_model(m, path)
    return path


@pytest.fixture(scope="session")
def client(tiny_model, tmp_path_factory):
    """Return a TestClient with the app wired to the tiny model."""
    import health_ai.ml_pipeline.inference as inf_mod
    from health_ai.backend.main import create_app
    from health_ai.backend.config import get_settings, Settings

    # Override model path in inference module
    inf_mod.MODEL_PATH = tiny_model
    inf_mod._model = None

    # Override settings model_path
    get_settings.cache_clear()

    app = create_app()
    return TestClient(app)


def _png_bytes(color=(100, 150, 200)):
    img = Image.new("RGB", (64, 64), color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


# ------------------------------------------------------------------ #
# Health endpoint                                                     #
# ------------------------------------------------------------------ #

class TestHealth:
    def test_health_ok(self, client):
        r = client.get("/health")
        assert r.status_code == 200
        d = r.json()
        assert d["status"] == "ok"
        assert "version" in d
        assert "llm_configured" in d

    def test_health_json_keys(self, client):
        d = client.get("/health").json()
        assert "model_exists" in d


# ------------------------------------------------------------------ #
# Predict endpoint                                                    #
# ------------------------------------------------------------------ #

class TestPredict:
    def test_predict_valid_image(self, client):
        r = client.post(
            "/api/predict",
            files={"file": ("lesion.png", _png_bytes(), "image/png")},
        )
        assert r.status_code == 200
        d = r.json()
        assert "predicted_class" in d
        assert 0.0 <= d["confidence"] <= 1.0
        assert len(d["probabilities"]) == 7
        assert len(d["top3"]) == 3
        assert d["latency_ms"] >= 0

    def test_predict_jpeg(self, client):
        img = Image.new("RGB", (128, 128), color=(200, 100, 50))
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        r = client.post(
            "/api/predict",
            files={"file": ("test.jpg", buf.getvalue(), "image/jpeg")},
        )
        assert r.status_code == 200

    def test_predict_invalid_file(self, client):
        r = client.post(
            "/api/predict",
            files={"file": ("text.txt", b"not an image", "text/plain")},
        )
        assert r.status_code == 400

    def test_predict_probabilities_sum_to_1(self, client):
        r = client.post(
            "/api/predict",
            files={"file": ("x.png", _png_bytes(), "image/png")},
        )
        probs = r.json()["probabilities"]
        total = sum(probs.values())
        assert abs(total - 1.0) < 1e-3

    def test_predict_top3_sorted(self, client):
        r = client.post(
            "/api/predict",
            files={"file": ("x.png", _png_bytes(), "image/png")},
        )
        top3 = r.json()["top3"]
        probs = [t["probability"] for t in top3]
        assert probs == sorted(probs, reverse=True)


# ------------------------------------------------------------------ #
# Analyze endpoint                                                    #
# ------------------------------------------------------------------ #

class TestAnalyze:
    def test_analyze_returns_report(self, client):
        r = client.post(
            "/api/analyze",
            files={"file": ("img.png", _png_bytes(), "image/png")},
        )
        assert r.status_code == 200
        d = r.json()
        assert "classification" in d
        assert "agent_report" in d
        assert "agent_steps" in d
        assert len(d["agent_steps"]) >= 4  # at least 4 tool calls

    def test_analyze_report_fields(self, client):
        r = client.post(
            "/api/analyze",
            files={"file": ("img.png", _png_bytes(), "image/png")},
        )
        rep = r.json()["agent_report"]
        for key in ("predicted_condition", "risk_level", "recommendation", "disclaimer"):
            assert key in rep, f"Missing key: {key}"

    def test_analyze_agent_steps_have_tool_names(self, client):
        r = client.post(
            "/api/analyze",
            files={"file": ("img.png", _png_bytes(), "image/png")},
        )
        steps = r.json()["agent_steps"]
        tools = {s["tool"] for s in steps}
        assert "get_class_info" in tools
        assert "assess_risk" in tools


# ------------------------------------------------------------------ #
# Ops endpoints                                                       #
# ------------------------------------------------------------------ #

class TestOps:
    def test_docs_available(self, client):
        r = client.get("/docs")
        assert r.status_code == 200

    def test_metrics_404_when_missing(self, client, monkeypatch):
        # Temporarily rename metrics file if it exists
        metrics_path = Path(__file__).parent.parent / "artifacts" / "metrics.json"
        renamed = False
        if metrics_path.exists():
            metrics_path.rename(str(metrics_path) + ".bak")
            renamed = True
        try:
            r = client.get("/api/metrics")
            assert r.status_code == 404
        finally:
            if renamed:
                Path(str(metrics_path) + ".bak").rename(metrics_path)
