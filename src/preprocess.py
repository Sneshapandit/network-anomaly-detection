"""Prepare UNSW-NB15 data and save the preprocessing contract for inference.

Run from the repository root with ``python -m src.preprocess``. The encoder
and scaler are fitted only on the training partition; validation, test, and
uploaded data are transformed with those same fitted objects.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
TARGET_COLUMN = "label"
NON_FEATURE_COLUMNS = ["label", "attack_cat", "id"]
RANDOM_STATE = 42
VALIDATION_SIZE = 0.20
MISSING_CATEGORY = "__MISSING__"


def split_features_and_target(dataframe: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return model features and binary labels, validating the expected schema."""
    missing = [column for column in NON_FEATURE_COLUMNS if column not in dataframe.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    return dataframe.drop(columns=NON_FEATURE_COLUMNS), dataframe[TARGET_COLUMN].astype(int)


def fit_preprocessor(features: pd.DataFrame):
    """Fit training-only preprocessing objects and return their metadata."""
    categorical_columns = features.select_dtypes(include=["object"]).columns.tolist()
    numerical_columns = [column for column in features.columns if column not in categorical_columns]
    numeric_fill_values = features[numerical_columns].median().to_dict()

    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    scaler = StandardScaler()
    encoder.fit(features[categorical_columns].fillna(MISSING_CATEGORY))
    scaler.fit(features[numerical_columns].fillna(numeric_fill_values))

    metadata = {
        "feature_columns": features.columns.tolist(),
        "categorical_columns": categorical_columns,
        "numerical_columns": numerical_columns,
        "numeric_fill_values": numeric_fill_values,
        "missing_category": MISSING_CATEGORY,
        "random_state": RANDOM_STATE,
        "validation_size": VALIDATION_SIZE,
    }
    return encoder, scaler, metadata


def transform_features(
    features: pd.DataFrame,
    encoder: OneHotEncoder,
    scaler: StandardScaler,
    metadata: dict,
) -> np.ndarray:
    """Transform data using already-fitted objects without fitting on this data."""
    expected = metadata["feature_columns"]
    missing = [column for column in expected if column not in features.columns]
    if missing:
        raise ValueError(f"Input is missing required feature columns: {missing}")

    ordered_features = features.loc[:, expected].copy()
    categorical_columns = metadata["categorical_columns"]
    numerical_columns = metadata["numerical_columns"]
    ordered_features[numerical_columns] = ordered_features[numerical_columns].apply(
        pd.to_numeric, errors="coerce"
    ).replace([np.inf, -np.inf], np.nan).fillna(metadata["numeric_fill_values"])
    ordered_features[categorical_columns] = ordered_features[categorical_columns].fillna(
        metadata["missing_category"]
    )

    numerical = scaler.transform(ordered_features[numerical_columns])
    categorical = encoder.transform(ordered_features[categorical_columns])
    return np.hstack([numerical, categorical]).astype(np.float32)


def build_training_profile(features: pd.DataFrame, metadata: dict) -> dict:
    """Create lightweight reference statistics for uploaded-data quality checks."""
    profile = {"numeric": {}, "categorical": {}}
    for column in metadata["numerical_columns"]:
        values = pd.to_numeric(features[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
        values = values.fillna(metadata["numeric_fill_values"][column])
        profile["numeric"][column] = {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=0)),
            "missing_rate": float(features[column].isna().mean()),
        }
    for column in metadata["categorical_columns"]:
        values = features[column].fillna(metadata["missing_category"]).astype(str)
        profile["categorical"][column] = {
            "missing_rate": float(features[column].isna().mean()),
            "top_values": values.value_counts(normalize=True).head(10).to_dict(),
        }
    return profile


def save_artifacts(
    encoder: OneHotEncoder, scaler: StandardScaler, metadata: dict, training_profile: dict
) -> None:
    """Save every artifact needed to reproduce the training transformation."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(encoder, PROCESSED_DIR / "encoder.pkl")
    joblib.dump(scaler, PROCESSED_DIR / "scaler.pkl")
    joblib.dump(metadata["categorical_columns"], PROCESSED_DIR / "categorical_columns.pkl")
    joblib.dump(metadata["numerical_columns"], PROCESSED_DIR / "numerical_columns.pkl")
    joblib.dump(metadata, PROCESSED_DIR / "preprocessing_metadata.pkl")
    (PROCESSED_DIR / "training_profile.json").write_text(
        json.dumps(training_profile, indent=2), encoding="utf-8"
    )


def main() -> None:
    train_data = pd.read_csv(RAW_DIR / "UNSW_NB15_training-set.csv")
    test_data = pd.read_csv(RAW_DIR / "UNSW_NB15_testing-set.csv")
    train_features, train_labels = split_features_and_target(train_data)
    test_features, test_labels = split_features_and_target(test_data)

    fit_features, validation_features, fit_labels, validation_labels = train_test_split(
        train_features,
        train_labels,
        test_size=VALIDATION_SIZE,
        stratify=train_labels,
        random_state=RANDOM_STATE,
    )
    encoder, scaler, metadata = fit_preprocessor(fit_features)

    datasets = {
        "X_train.npy": transform_features(fit_features, encoder, scaler, metadata),
        "y_train.npy": fit_labels.to_numpy(dtype=np.int8),
        "X_validation.npy": transform_features(validation_features, encoder, scaler, metadata),
        "y_validation.npy": validation_labels.to_numpy(dtype=np.int8),
        "X_test.npy": transform_features(test_features, encoder, scaler, metadata),
        "y_test.npy": test_labels.to_numpy(dtype=np.int8),
    }
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for filename, values in datasets.items():
        np.save(PROCESSED_DIR / filename, values)
    save_artifacts(encoder, scaler, metadata, build_training_profile(fit_features, metadata))

    print(f"Training features: {datasets['X_train.npy'].shape}")
    print(f"Validation features: {datasets['X_validation.npy'].shape}")
    print(f"Test features: {datasets['X_test.npy'].shape}")
    print(f"Saved preprocessing artifacts to: {PROCESSED_DIR}")


if __name__ == "__main__":
    main()
