"""Predict failure risk for new equipment sensor data."""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.feature_engineering import add_features
from src.validation import (
    NON_NEGATIVE_COLUMNS,
    REQUIRED_COLUMNS,
    validate_input,
)

MODELS_DIR = ROOT / "models"

REQUIRED_COLUMNS = list(REQUIRED_COLUMNS)
NON_NEGATIVE_COLUMNS = list(NON_NEGATIVE_COLUMNS)
SENSOR_COLUMNS = list(REQUIRED_COLUMNS)


def load_artifacts():
    model = joblib.load(MODELS_DIR / "failure_model.joblib")
    scaler = joblib.load(MODELS_DIR / "scaler.joblib")
    feature_cols = json.loads((MODELS_DIR / "feature_columns.json").read_text())
    return model, scaler, feature_cols


def load_threshold(default=0.5):
    """Load the tuned decision threshold if available."""
    for name in ("threshold.json", "decision_threshold.json"):
        path = MODELS_DIR / name
        if path.exists():
            try:
                data = json.loads(path.read_text())
                if isinstance(data, dict):
                    for key in ("threshold", "decision_threshold", "value"):
                        if key in data:
                            return float(data[key])
                return float(data)
            except (ValueError, TypeError, json.JSONDecodeError):
                continue
    return float(default)


def validate_input_df(df):
    return validate_input(df)


# Re-export for convenience / discoverability.
validate_input = validate_input
validate_sensor_data = validate_input
validate_dataframe = validate_input


def predict(df, threshold=None):
    """Return (labels, probabilities) for a dataframe of sensor readings."""
    df = validate_input(df)
    df = add_features(df.copy())
    model, scaler, feature_cols = load_artifacts()
    X = df[feature_cols]
    Xs = scaler.transform(X)
    proba = model.predict_proba(Xs)[:, 1] if hasattr(model, "predict_proba") else None
    if threshold is None:
        threshold = load_threshold(0.5)
    if proba is not None:
        labels = (proba >= threshold).astype(int)
    else:
        labels = model.predict(Xs)
    return labels, proba


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("csv", help="Input CSV path")
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    labels, proba = predict(df)
    out = df.copy()
    out["predicted_failure"] = labels
    if proba is not None:
        out["failure_probability"] = proba
    print(out.head().to_string(index=False))
    print(f"Rows: {len(out)}, predicted failures: {int(labels.sum())}")


if __name__ == "__main__":
    main()
