"""Evaluate the saved production threshold on the untouched test set."""

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report

from src.evaluation.metrics import detection_metrics


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def main() -> None:
    threshold_config = json.loads((PROCESSED_DIR / "threshold.json").read_text(encoding="utf-8"))
    threshold = float(threshold_config["threshold"])
    y_test = np.load(PROCESSED_DIR / "y_test.npy")
    reconstruction_error = np.load(PROCESSED_DIR / "reconstruction_error.npy")
    predictions = (reconstruction_error > threshold).astype(np.int8)

    print(f"Production threshold: {threshold:.8f}")
    print("\nMetrics:")
    print(json.dumps(detection_metrics(y_test, predictions, reconstruction_error), indent=2))
    print("\nClassification report:")
    print(classification_report(y_test, predictions, target_names=["Normal", "Anomaly"], zero_division=0))
    print("\nMetrics saved during training:")
    print(json.dumps(threshold_config["test_metrics"], indent=2))


if __name__ == "__main__":
    main()
