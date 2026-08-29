"""Shared, operationally useful metrics for anomaly-detection evaluations."""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def detection_metrics(labels: np.ndarray, predictions: np.ndarray, scores: np.ndarray | None = None) -> dict:
    """Return classification and ranking metrics without hiding alert trade-offs."""
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    true_negative, false_positive, false_negative, true_positive = matrix.ravel()
    results = {
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "false_positive_rate": float(false_positive / (false_positive + true_negative))
        if false_positive + true_negative
        else 0.0,
        "false_negative_rate": float(false_negative / (false_negative + true_positive))
        if false_negative + true_positive
        else 0.0,
        "confusion_matrix": matrix.tolist(),
    }
    if scores is not None and len(np.unique(labels)) == 2:
        results["roc_auc"] = float(roc_auc_score(labels, scores))
        results["average_precision"] = float(average_precision_score(labels, scores))
    return results
