"""Reusable inference for uploaded UNSW-NB15-style network traffic CSVs."""

import json
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.monitoring.drift import build_data_quality_report
from src.preprocess import NON_FEATURE_COLUMNS, transform_features


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ARTIFACT_DIR = PROJECT_ROOT / "data" / "processed"


@lru_cache(maxsize=4)
def load_inference_artifacts(artifact_dir: Path = DEFAULT_ARTIFACT_DIR) -> tuple:
    """Load the model, preprocessing contract, and one production threshold."""
    required = [
        "anomaly_autoencoder.keras",
        "encoder.pkl",
        "scaler.pkl",
        "preprocessing_metadata.pkl",
        "threshold.json",
    ]
    missing = [name for name in required if not (artifact_dir / name).exists()]
    if missing:
        raise FileNotFoundError(
            "Inference artifacts are missing: " + ", ".join(missing) + ". Run preprocessing and training first."
        )

    # Imported lazily so validation/preprocessing tests do not need TensorFlow.
    from tensorflow.keras.models import load_model

    model = load_model(artifact_dir / "anomaly_autoencoder.keras")
    encoder = joblib.load(artifact_dir / "encoder.pkl")
    scaler = joblib.load(artifact_dir / "scaler.pkl")
    metadata = joblib.load(artifact_dir / "preprocessing_metadata.pkl")
    threshold_config = json.loads((artifact_dir / "threshold.json").read_text(encoding="utf-8"))
    return model, encoder, scaler, metadata, float(threshold_config["threshold"])


def load_monitoring_profile(artifact_dir: Path = DEFAULT_ARTIFACT_DIR) -> dict:
    """Load the training reference statistics used for upload-quality reporting."""
    profile_path = artifact_dir / "training_profile.json"
    if not profile_path.exists():
        raise FileNotFoundError("training_profile.json is missing. Run preprocessing before inference.")
    return json.loads(profile_path.read_text(encoding="utf-8"))


def prepare_features(dataframe: pd.DataFrame, encoder, scaler, metadata: dict) -> np.ndarray:
    """Remove optional target columns and apply the fitted training transformation."""
    if dataframe.empty:
        raise ValueError("The uploaded CSV contains no data rows.")
    features = dataframe.drop(columns=NON_FEATURE_COLUMNS, errors="ignore")
    return transform_features(features, encoder, scaler, metadata)


def _processed_feature_names(encoder, metadata: dict) -> list[str]:
    """Return names aligned to the numeric-plus-one-hot feature matrix."""
    categorical_names = encoder.get_feature_names_out(metadata["categorical_columns"]).tolist()
    return metadata["numerical_columns"] + categorical_names


def _severity_labels(errors: np.ndarray, predictions: np.ndarray, threshold: float) -> np.ndarray:
    """Group alerts by their error relative to the production threshold."""
    severity = np.full(len(errors), "Normal", dtype=object)
    anomaly_errors = errors[predictions == 1]
    severity[predictions == 1] = np.select(
        [anomaly_errors <= threshold * 2, anomaly_errors <= threshold * 5],
        ["Low", "Medium"],
        default="High",
    )
    return severity


def predict_dataframe(dataframe: pd.DataFrame, artifact_dir: Path = DEFAULT_ARTIFACT_DIR) -> pd.DataFrame:
    """Return predictions, severity, and top reconstruction-error contributors."""
    model, encoder, scaler, metadata, threshold = load_inference_artifacts(artifact_dir)
    features = prepare_features(dataframe, encoder, scaler, metadata)
    reconstructed = model.predict(features, verbose=0)
    feature_errors = np.square(features - reconstructed)
    errors = np.mean(feature_errors, axis=1)
    predictions = (errors > threshold).astype(np.int8)
    feature_names = np.asarray(_processed_feature_names(encoder, metadata))
    top_indices = np.argsort(feature_errors, axis=1)[:, -3:][:, ::-1]
    contributors = ["; ".join(feature_names[indices]) for indices in top_indices]

    return pd.DataFrame(
        {
            "sample_id": dataframe.index,
            "reconstruction_error": errors,
            "prediction": predictions,
            "prediction_label": np.where(predictions == 1, "Anomaly", "Normal"),
            "severity": _severity_labels(errors, predictions, threshold),
            "top_contributors": contributors,
        }
    )


def inspect_upload(dataframe: pd.DataFrame, artifact_dir: Path = DEFAULT_ARTIFACT_DIR) -> dict:
    """Return schema and drift checks for an uploaded CSV without fitting anything."""
    _, encoder, scaler, metadata, _ = load_inference_artifacts(artifact_dir)
    del scaler
    return build_data_quality_report(dataframe, metadata, encoder, load_monitoring_profile(artifact_dir))
