"""Predict failure risk for new equipment sensor data."""

import json
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.feature_engineering import add_features

MODELS_DIR = ROOT / "models"


def load_artifacts():
    model = joblib.load(MODELS_DIR / "failure_model.joblib")
    scaler = joblib.load(MODELS_DIR / "scaler.joblib")
    feature_cols = json.loads((MODELS_DIR / "feature_columns.json").read_text())
    return model, scaler, feature_cols


def predict(df):
    """Return (labels, probabilities) for a dataframe of sensor readings."""
    df = add_features(df.copy())
    model, scaler, feature_cols = load_artifacts()
    X = df[feature_cols]
    Xs = scaler.transform(X)
    labels = model.predict(Xs)
    proba = model.predict_proba(Xs)[:, 1] if hasattr(model, "predict_proba") else None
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
