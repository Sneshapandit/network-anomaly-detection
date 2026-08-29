"""Benchmark the autoencoder against an unsupervised Isolation Forest baseline.

The baseline is trained only on normal traffic and uses validation labels only
to select its decision threshold. It never uses the test set for calibration.
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_recall_curve

from src.evaluation.metrics import detection_metrics


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RANDOM_SEED = 42


def threshold_for_f1(labels: np.ndarray, anomaly_scores: np.ndarray) -> float:
    """Select an anomaly-score threshold on validation data only."""
    precision, recall, thresholds = precision_recall_curve(labels, anomaly_scores)
    f1_scores = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
    return float(thresholds[int(np.argmax(f1_scores))])


def main() -> None:
    x_train = np.load(PROCESSED_DIR / "X_train.npy")
    y_train = np.load(PROCESSED_DIR / "y_train.npy")
    x_validation = np.load(PROCESSED_DIR / "X_validation.npy")
    y_validation = np.load(PROCESSED_DIR / "y_validation.npy")
    x_test = np.load(PROCESSED_DIR / "X_test.npy")
    y_test = np.load(PROCESSED_DIR / "y_test.npy")

    model = IsolationForest(
        n_estimators=200,
        max_samples=256,
        contamination="auto",
        random_state=RANDOM_SEED,
        # Single-worker execution is portable across Windows, CI, and containers.
        n_jobs=1,
    )
    model.fit(x_train[y_train == 0])
    # Higher scores mean more anomalous, which matches the autoencoder contract.
    validation_scores = -model.decision_function(x_validation)
    test_scores = -model.decision_function(x_test)
    threshold = threshold_for_f1(y_validation, validation_scores)
    record = {
        "model_name": "isolation_forest_normal_only_baseline",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "parameters": model.get_params(),
        "threshold": threshold,
        "selection_method": "maximum_f1_on_validation_set",
        "validation_metrics": detection_metrics(
            y_validation, (validation_scores > threshold).astype(np.int8), validation_scores
        ),
        "test_metrics": detection_metrics(y_test, (test_scores > threshold).astype(np.int8), test_scores),
    }
    (PROCESSED_DIR / "isolation_forest_baseline.json").write_text(
        json.dumps(record, indent=2, default=str), encoding="utf-8"
    )
    print(json.dumps(record["test_metrics"], indent=2))


if __name__ == "__main__":
    main()
