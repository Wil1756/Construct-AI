import os
import sys
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import json

import joblib
import numpy as np
import pandas as pd

from src.feature_engineering import add_features
from src.predict import load_threshold, predict


class TestPrediction(unittest.TestCase):
    def test_predict_returns_labels_and_probabilities(self):
        df = pd.DataFrame(
            {
                "engine_temperature": [85.0, 105.0],
                "oil_temperature": [90.0, 110.0],
                "hydraulic_pressure": [180.0, 170.0],
                "vibration": [2.0, 6.0],
                "engine_rpm": [1800.0, 1700.0],
                "fuel_consumption": [15.0, 14.0],
                "operating_hours": [1000, 2000],
            }
        )
        labels, proba = predict(df)
        self.assertEqual(len(labels), 2)
        self.assertIsNotNone(proba)
        self.assertEqual(len(proba), 2)
        for p in proba:
            self.assertGreaterEqual(p, 0.0)
            self.assertLessEqual(p, 1.0)

    def test_anomaly_model_predicts(self):
        from pathlib import Path

        models_dir = Path(ROOT) / "models"
        anomaly = joblib.load(models_dir / "anomaly_model.joblib")
        scaler = joblib.load(models_dir / "scaler.joblib")
        feature_cols = json.loads((models_dir / "feature_columns.json").read_text())

        df = pd.DataFrame(
            {
                "engine_temperature": [85.0, 105.0],
                "oil_temperature": [90.0, 110.0],
                "hydraulic_pressure": [180.0, 170.0],
                "vibration": [2.0, 6.0],
                "engine_rpm": [1800.0, 1700.0],
                "fuel_consumption": [15.0, 14.0],
                "operating_hours": [1000, 2000],
            }
        )
        df = add_features(df)
        Xs = scaler.transform(df[feature_cols])
        preds = anomaly.predict(Xs)
        self.assertEqual(len(preds), 2)
        for p in preds:
            self.assertIn(p, (-1, 1))


class TestTunedThreshold(unittest.TestCase):
    def _df(self):
        return pd.DataFrame(
            {
                "engine_temperature": [85.0, 105.0],
                "oil_temperature": [90.0, 110.0],
                "hydraulic_pressure": [180.0, 170.0],
                "vibration": [2.0, 6.0],
                "engine_rpm": [1800.0, 1700.0],
                "fuel_consumption": [15.0, 14.0],
                "operating_hours": [1000, 2000],
            }
        )

    def test_load_threshold_returns_tuned_value(self):
        thr = load_threshold()
        self.assertAlmostEqual(thr, 0.25, places=6)

    def test_predict_uses_tuned_threshold(self):
        df = self._df()
        labels, proba = predict(df)
        expected = (np.asarray(proba) >= load_threshold()).astype(int)
        np.testing.assert_array_equal(np.asarray(labels), expected)

    def test_predict_threshold_override(self):
        df = self._df()
        labels, proba = predict(df, threshold=0.99)
        expected = (np.asarray(proba) >= 0.99).astype(int)
        np.testing.assert_array_equal(np.asarray(labels), expected)

    def test_predict_rejects_invalid_input(self):
        df = self._df()
        df.loc[0, "vibration"] = -1.0
        with self.assertRaises(ValueError):
            predict(df)


if __name__ == "__main__":
    unittest.main()
