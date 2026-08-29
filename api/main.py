"""FastAPI service for anomaly inference, explanations, and quality checks."""

import json
import logging
import os
import time
import uuid
from io import BytesIO
from pathlib import Path

import pandas as pd
from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.security import APIKeyHeader

from src.inference.predict import (
    DEFAULT_ARTIFACT_DIR,
    inspect_upload,
    load_inference_artifacts,
    predict_dataframe,
)


MAX_UPLOAD_BYTES = 25 * 1024 * 1024
API_KEY = os.getenv("INFERENCE_API_KEY")
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
logger = logging.getLogger("anomaly_api")


def require_api_key(api_key: str | None = Depends(api_key_header)) -> None:
    """Protect inference endpoints when an API key is configured.

    Local development remains frictionless when ``INFERENCE_API_KEY`` is not
    set. Deployments should always set it and send the value in ``X-API-Key``.
    """
    if API_KEY and api_key != API_KEY:
        raise HTTPException(status_code=401, detail="A valid X-API-Key is required.")


app = FastAPI(
    title="AI Network Anomaly Detection API",
    version="1.0.0",
    description="Inference, explanation, and data-quality endpoints for the saved autoencoder.",
)


@app.middleware("http")
async def request_context(request: Request, call_next):
    """Attach a traceable request ID and log only operational metadata."""
    request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
    started_at = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        logger.exception("request_failed request_id=%s path=%s", request_id, request.url.path)
        raise
    response.headers["X-Request-ID"] = request_id
    logger.info(
        "request_complete request_id=%s method=%s path=%s status=%s duration_ms=%.1f",
        request_id,
        request.method,
        request.url.path,
        response.status_code,
        (time.perf_counter() - started_at) * 1000,
    )
    return response


@app.get("/health")
def health() -> dict:
    """Confirm that the API can load a complete, compatible inference artifact set."""
    try:
        model, _, _, metadata, threshold = load_inference_artifacts(DEFAULT_ARTIFACT_DIR)
        return {
            "status": "healthy",
            "model_input_features": int(model.input_shape[-1]),
            "configured_features": len(metadata["feature_columns"]),
            "threshold": threshold,
        }
    except Exception as error:
        raise HTTPException(status_code=503, detail=f"Inference artifacts are unavailable: {error}") from error


@app.get("/metadata", dependencies=[Depends(require_api_key)])
def metadata() -> dict:
    """Expose non-sensitive model and threshold details for clients and monitoring."""
    try:
        threshold = json.loads((DEFAULT_ARTIFACT_DIR / "threshold.json").read_text(encoding="utf-8"))
        model_path = DEFAULT_ARTIFACT_DIR / "model_metadata.json"
        model = json.loads(model_path.read_text(encoding="utf-8")) if model_path.exists() else {}
        return {"threshold": threshold, "model": model}
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


@app.post("/predict", dependencies=[Depends(require_api_key)])
async def predict(file: UploadFile = File(...)) -> dict:
    """Score an uploaded CSV and return predictions plus quality/drift diagnostics."""
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Upload a CSV file.")
    payload = await file.read()
    if not payload.strip():
        raise HTTPException(status_code=400, detail="The uploaded CSV is empty.")
    if len(payload) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="CSV exceeds the 25 MB upload limit.")
    try:
        dataframe = pd.read_csv(BytesIO(payload))
    except (UnicodeDecodeError, pd.errors.ParserError) as error:
        raise HTTPException(status_code=400, detail=f"Could not parse CSV: {error}") from error

    quality = inspect_upload(dataframe)
    if quality["status"] == "invalid":
        raise HTTPException(status_code=422, detail={"message": "Required feature columns are missing.", "quality": quality})
    try:
        predictions = predict_dataframe(dataframe)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    anomaly_count = int(predictions["prediction"].sum())
    logger.info(
        "inference_complete filename=%s samples=%s anomalies=%s",
        Path(file.filename).name,
        len(predictions),
        anomaly_count,
    )
    return {
        "summary": {
            "total_samples": int(len(predictions)),
            "normal_samples": int(len(predictions) - anomaly_count),
            "anomaly_samples": anomaly_count,
            "anomaly_rate": anomaly_count / len(predictions) if len(predictions) else 0,
        },
        "quality": quality,
        "predictions": predictions.to_dict(orient="records"),
    }
