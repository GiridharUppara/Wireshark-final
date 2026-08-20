"""
main.py — FastAPI backend for AI Health Demo.

Endpoints:
  GET  /health                  — liveness / readiness
  POST /api/predict             — classify skin lesion image
  POST /api/analyze             — full agentic analysis pipeline
  GET  /api/metrics             — latest training metrics
  GET  /api/model-info          — model metadata
  POST /api/reload-model        — hot-reload model from disk
"""

import io
import json
import logging
import time
from pathlib import Path

from fastapi import FastAPI, File, UploadFile, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from PIL import Image

from health_ai.backend.config import get_settings, Settings
from health_ai.backend.agent import run_agent
from health_ai.ml_pipeline.dataset import CLASS_NAMES
from health_ai.ml_pipeline.inference import predict_image, reload_model

logger = logging.getLogger(__name__)
ARTIFACTS_DIR = Path(__file__).parent.parent / "artifacts"


def create_app() -> FastAPI:
    settings = get_settings()

    app = FastAPI(
        title=settings.app_title,
        version=settings.app_version,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ---------------------------------------------------------------- #
    # Health                                                            #
    # ---------------------------------------------------------------- #

    @app.get("/health", tags=["ops"])
    def health():
        return {
            "status": "ok",
            "version": settings.app_version,
            "llm_configured": settings.llm_ok(),
            "model_path": settings.model_path,
            "model_exists": Path(settings.model_path).exists(),
        }

    # ---------------------------------------------------------------- #
    # Predict                                                           #
    # ---------------------------------------------------------------- #

    @app.post("/api/predict", tags=["inference"])
    async def predict(file: UploadFile = File(...)):
        """
        Classify a skin lesion image.

        Returns:
            predicted_class, confidence, probabilities, latency_ms, top3
        """
        _validate_image_file(file, settings)
        image = await _read_image(file)

        try:
            result = predict_image(image)
        except RuntimeError as e:
            raise HTTPException(status_code=503, detail=str(e))

        return {
            "predicted_class": result.predicted_class,
            "confidence": result.confidence,
            "probabilities": result.probabilities,
            "latency_ms": result.latency_ms,
            "top3": result.top3,
            "class_names": CLASS_NAMES,
        }

    # ---------------------------------------------------------------- #
    # Analyze (agentic pipeline)                                        #
    # ---------------------------------------------------------------- #

    @app.post("/api/analyze", tags=["inference"])
    async def analyze(file: UploadFile = File(...)):
        """
        Full agentic health analysis pipeline:
          1. ML classification
          2. Multi-step agent: class info → risk assessment → report
        """
        _validate_image_file(file, settings)
        image = await _read_image(file)

        try:
            clf_result = predict_image(image)
        except RuntimeError as e:
            raise HTTPException(status_code=503, detail=str(e))

        classification_dict = {
            "predicted_class": clf_result.predicted_class,
            "confidence": clf_result.confidence,
            "probabilities": clf_result.probabilities,
            "top3": clf_result.top3,
        }

        agent_result = run_agent(classification_dict, settings)

        return {
            "classification": classification_dict,
            "agent_report": agent_result.report,
            "agent_steps": [
                {
                    "tool": s.tool,
                    "duration_ms": s.duration_ms,
                    "output": s.output,
                }
                for s in agent_result.steps
            ],
            "total_agent_ms": agent_result.total_ms,
            "used_llm": agent_result.used_llm,
        }

    # ---------------------------------------------------------------- #
    # Metrics & model info                                              #
    # ---------------------------------------------------------------- #

    @app.get("/api/metrics", tags=["ops"])
    def get_metrics():
        metrics_path = ARTIFACTS_DIR / "metrics.json"
        if not metrics_path.exists():
            raise HTTPException(status_code=404, detail="Metrics not found. Run training first.")
        with open(metrics_path) as f:
            return json.load(f)

    @app.get("/api/model-info", tags=["ops"])
    def model_info():
        model_path = Path(settings.model_path)
        summary_path = ARTIFACTS_DIR / "training_summary.json"
        info = {
            "model_path": str(model_path),
            "model_exists": model_path.exists(),
            "model_size_bytes": model_path.stat().st_size if model_path.exists() else None,
        }
        if summary_path.exists():
            with open(summary_path) as f:
                info["training_summary"] = json.load(f)
        return info

    @app.post("/api/reload-model", tags=["ops"])
    def reload():
        try:
            reload_model()
            return {"status": "ok", "message": "Model reloaded."}
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.get("/api/artifacts/{filename}", tags=["ops"])
    def get_artifact(filename: str):
        """Serve confusion matrix / ROC curve plots."""
        safe_name = Path(filename).name  # prevent path traversal
        path = ARTIFACTS_DIR / safe_name
        if not path.exists():
            raise HTTPException(status_code=404, detail="Artifact not found")
        return FileResponse(path)

    return app


# ------------------------------------------------------------------ #
# Helpers                                                            #
# ------------------------------------------------------------------ #

def _validate_image_file(file: UploadFile, settings: Settings):
    allowed = {"image/jpeg", "image/png", "image/webp", "image/bmp"}
    if file.content_type and file.content_type not in allowed:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported content type: {file.content_type}. Use JPEG, PNG, WEBP, or BMP.",
        )


async def _read_image(file: UploadFile) -> Image.Image:
    data = await file.read()
    try:
        return Image.open(io.BytesIO(data))
    except Exception:
        raise HTTPException(status_code=400, detail="Could not decode image. Please upload a valid image file.")


app = create_app()

if __name__ == "__main__":
    import uvicorn
    s = get_settings()
    uvicorn.run("health_ai.backend.main:app", host=s.host, port=s.port, reload=s.debug)
