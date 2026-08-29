"""Train the normal-only autoencoder and persist a validation-selected threshold."""

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import precision_recall_curve
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.models import Sequential

from src.evaluation.metrics import detection_metrics


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RANDOM_SEED = 42
EPOCHS = 60
BATCH_SIZE = 512


def reconstruction_errors(model, features: np.ndarray) -> np.ndarray:
    """Return per-row mean squared reconstruction error."""
    reconstructed = model.predict(features, batch_size=BATCH_SIZE, verbose=0)
    return np.mean(np.square(features - reconstructed), axis=1)


def select_threshold(validation_labels: np.ndarray, validation_errors: np.ndarray) -> tuple[float, dict]:
    """Choose the reconstruction-error threshold with the best validation F1."""
    precision, recall, thresholds = precision_recall_curve(validation_labels, validation_errors)
    if len(thresholds) == 0:
        raise ValueError("A threshold cannot be selected from an empty validation set.")

    f1_scores = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
    best_index = int(np.argmax(f1_scores))
    threshold = float(thresholds[best_index])
    predictions = (validation_errors > threshold).astype(np.int8)
    metrics = detection_metrics(validation_labels, predictions, validation_errors)
    return threshold, metrics


def build_autoencoder(feature_count: int) -> Sequential:
    """Create a compact tabular autoencoder with a 32-unit bottleneck."""
    model = Sequential(
        [
            Input(shape=(feature_count,)),
            Dense(256, activation="relu"),
            Dense(128, activation="relu"),
            Dense(64, activation="relu"),
            Dense(32, activation="relu", name="bottleneck"),
            Dense(64, activation="relu"),
            Dense(128, activation="relu"),
            Dense(256, activation="relu"),
            Dense(feature_count, activation="linear"),
        ]
    )
    model.compile(optimizer="adam", loss="mse")
    return model


def main() -> None:
    np.random.seed(RANDOM_SEED)
    tf.keras.utils.set_random_seed(RANDOM_SEED)
    x_train = np.load(PROCESSED_DIR / "X_train.npy")
    y_train = np.load(PROCESSED_DIR / "y_train.npy")
    x_validation = np.load(PROCESSED_DIR / "X_validation.npy")
    y_validation = np.load(PROCESSED_DIR / "y_validation.npy")
    x_test = np.load(PROCESSED_DIR / "X_test.npy")
    y_test = np.load(PROCESSED_DIR / "y_test.npy")

    x_train_normal = x_train[y_train == 0]
    if len(x_train_normal) == 0:
        raise ValueError("No normal samples were available for autoencoder training.")

    model = build_autoencoder(x_train.shape[1])
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", patience=3, factor=0.5, min_lr=1e-5),
    ]
    history = model.fit(
        x_train_normal,
        x_train_normal,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=0.2,
        shuffle=True,
        callbacks=callbacks,
        verbose=2,
    )
    model.save(PROCESSED_DIR / "anomaly_autoencoder.keras")

    normal_errors = reconstruction_errors(model, x_train_normal)
    validation_errors = reconstruction_errors(model, x_validation)
    test_errors = reconstruction_errors(model, x_test)
    threshold, validation_metrics = select_threshold(y_validation, validation_errors)
    test_predictions = (test_errors > threshold).astype(np.int8)
    test_metrics = detection_metrics(y_test, test_predictions, test_errors)

    np.save(PROCESSED_DIR / "normal_reconstruction_error.npy", normal_errors)
    np.save(PROCESSED_DIR / "validation_reconstruction_error.npy", validation_errors)
    np.save(PROCESSED_DIR / "reconstruction_error.npy", test_errors)
    np.save(PROCESSED_DIR / "y_pred.npy", test_predictions)
    created_at = datetime.now(timezone.utc).isoformat()
    threshold_artifact = {
        "threshold": threshold,
        "selection_method": "maximum_f1_on_validation_set",
        "created_at_utc": created_at,
        "model_file": "anomaly_autoencoder.keras",
        "feature_count": int(x_train.shape[1]),
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
    }
    (PROCESSED_DIR / "threshold.json").write_text(
        json.dumps(threshold_artifact, indent=2), encoding="utf-8"
    )
    model_metadata = {
        "model_name": "normal_only_dense_autoencoder",
        "created_at_utc": created_at,
        "random_seed": RANDOM_SEED,
        "feature_count": int(x_train.shape[1]),
        "architecture": [256, 128, 64, 32, 64, 128, 256, int(x_train.shape[1])],
        "bottleneck_units": 32,
        "optimizer": "adam",
        "loss": "mse",
        "epochs_requested": EPOCHS,
        "epochs_completed": len(history.history["loss"]),
        "batch_size": BATCH_SIZE,
        "normal_training_samples": int(len(x_train_normal)),
        "validation_samples": int(len(x_validation)),
        "test_samples": int(len(x_test)),
        "best_normal_validation_loss": float(min(history.history["val_loss"])),
        "tensorflow_version": tf.__version__,
    }
    experiment_record = {
        "experiment_name": "dense_autoencoder_validation_f1_threshold",
        "created_at_utc": created_at,
        "model_metadata": model_metadata,
        "threshold": threshold,
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
    }
    (PROCESSED_DIR / "model_metadata.json").write_text(
        json.dumps(model_metadata, indent=2), encoding="utf-8"
    )
    (PROCESSED_DIR / "experiment_results.json").write_text(
        json.dumps(experiment_record, indent=2), encoding="utf-8"
    )
    print(json.dumps({"threshold": threshold, "test_metrics": test_metrics}, indent=2))


if __name__ == "__main__":
    main()
