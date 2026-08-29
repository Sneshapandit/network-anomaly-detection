"""Focused tests for preprocessing reuse and inference input validation."""

import unittest
from unittest.mock import patch

import pandas as pd
from fastapi.testclient import TestClient

from api import main as api_main
from src.evaluation.metrics import detection_metrics
from src.inference.predict import prepare_features
from src.preprocess import fit_preprocessor, transform_features


class PreprocessingContractTests(unittest.TestCase):
    def setUp(self):
        self.training_features = pd.DataFrame(
            {
                "dur": [0.1, 0.2, 0.3],
                "spkts": [1, 2, 3],
                "proto": ["tcp", "udp", "tcp"],
            }
        )
        self.encoder, self.scaler, self.metadata = fit_preprocessor(self.training_features)

    def test_unknown_categories_keep_the_training_feature_shape(self):
        uploaded_features = pd.DataFrame(
            {"dur": [0.4], "spkts": [4], "proto": ["previously-unseen"]}
        )

        transformed = transform_features(
            uploaded_features, self.encoder, self.scaler, self.metadata
        )

        self.assertEqual(transformed.shape, (1, 4))


class EvaluationAndApiTests(unittest.TestCase):
    def setUp(self):
        self.training_features = pd.DataFrame(
            {
                "dur": [0.1, 0.2, 0.3],
                "spkts": [1, 2, 3],
                "proto": ["tcp", "udp", "tcp"],
            }
        )
        self.encoder, self.scaler, self.metadata = fit_preprocessor(self.training_features)

    def test_detection_metrics_include_operational_error_rates(self):
        results = detection_metrics(
            labels=pd.Series([0, 0, 1, 1]).to_numpy(),
            predictions=pd.Series([0, 1, 0, 1]).to_numpy(),
            scores=pd.Series([0.1, 0.8, 0.4, 0.9]).to_numpy(),
        )

        self.assertEqual(results["confusion_matrix"], [[1, 1], [1, 1]])
        self.assertEqual(results["false_positive_rate"], 0.5)
        self.assertEqual(results["false_negative_rate"], 0.5)
        self.assertIn("roc_auc", results)
        self.assertIn("average_precision", results)

    def test_protected_predict_rejects_missing_key_before_loading_artifacts(self):
        client = TestClient(api_main.app)
        with patch.object(api_main, "API_KEY", "test-secret"):
            response = client.post("/predict", files={"file": ("traffic.csv", b"", "text/csv")})

        self.assertEqual(response.status_code, 401)

    def test_predict_rejects_empty_csv_with_valid_key(self):
        client = TestClient(api_main.app)
        with patch.object(api_main, "API_KEY", "test-secret"):
            response = client.post(
                "/predict",
                files={"file": ("traffic.csv", b"   ", "text/csv")},
                headers={"X-API-Key": "test-secret"},
            )

        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["detail"], "The uploaded CSV is empty.")

    def test_missing_required_column_is_rejected(self):
        incomplete_features = pd.DataFrame({"dur": [0.4], "proto": ["tcp"]})

        with self.assertRaisesRegex(ValueError, "missing required feature columns"):
            transform_features(incomplete_features, self.encoder, self.scaler, self.metadata)

    def test_optional_target_columns_are_removed_before_transformation(self):
        uploaded_data = pd.DataFrame(
            {
                "dur": [0.4],
                "spkts": [4],
                "proto": ["tcp"],
                "label": [1],
                "attack_cat": ["Generic"],
                "id": [999],
            }
        )

        transformed = prepare_features(
            uploaded_data, self.encoder, self.scaler, self.metadata
        )

        self.assertEqual(transformed.shape, (1, 4))


if __name__ == "__main__":
    unittest.main()
