"""Lightweight schema and distribution checks for uploaded network traffic."""

import numpy as np
import pandas as pd


def build_data_quality_report(
    dataframe: pd.DataFrame,
    metadata: dict,
    encoder,
    training_profile: dict,
) -> dict:
    """Compare uploaded traffic with the training reference without altering it."""
    expected = set(metadata["feature_columns"])
    optional = {"label", "attack_cat", "id"}
    present = set(dataframe.columns)
    missing_columns = sorted(expected - present)
    unexpected_columns = sorted(present - expected - optional)
    numeric_report = {}
    categorical_report = {}

    for column in metadata["numerical_columns"]:
        if column not in dataframe:
            continue
        values = pd.to_numeric(dataframe[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
        reference = training_profile["numeric"][column]
        standard_deviations = (
            abs(float(values.mean()) - reference["mean"]) / reference["std"]
            if reference["std"] > 1e-12 and values.notna().any()
            else 0.0
        )
        numeric_report[column] = {
            "missing_rate": float(values.isna().mean()),
            "mean_shift_standard_deviations": round(standard_deviations, 3),
            "status": "elevated" if standard_deviations >= 2 else "stable",
        }

    for index, column in enumerate(metadata["categorical_columns"]):
        if column not in dataframe:
            continue
        values = dataframe[column].fillna(metadata["missing_category"]).astype(str)
        known_values = {str(value) for value in encoder.categories_[index]}
        unknown_rate = float((~values.isin(known_values)).mean())
        categorical_report[column] = {
            "missing_rate": float(dataframe[column].isna().mean()),
            "unknown_category_rate": round(unknown_rate, 4),
            "status": "elevated" if unknown_rate >= 0.05 else "stable",
        }

    elevated = any(item["status"] == "elevated" for item in numeric_report.values()) or any(
        item["status"] == "elevated" for item in categorical_report.values()
    )
    status = "invalid" if missing_columns else "attention" if elevated else "ready"
    return {
        "status": status,
        "row_count": int(len(dataframe)),
        "missing_required_columns": missing_columns,
        "unexpected_columns": unexpected_columns,
        "numeric_checks": numeric_report,
        "categorical_checks": categorical_report,
    }
