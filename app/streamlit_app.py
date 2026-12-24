import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.feature_engineering import add_features
from src.predict import predict

MODELS_DIR = ROOT / "models"


@st.cache_resource
def load_models():
    failure_model = joblib.load(MODELS_DIR / "failure_model.joblib")
    anomaly_model = joblib.load(MODELS_DIR / "anomaly_model.joblib")
    scaler = joblib.load(MODELS_DIR / "scaler.joblib")
    feature_cols = json.loads((MODELS_DIR / "feature_columns.json").read_text())
    return failure_model, anomaly_model, scaler, feature_cols


def main():
    st.title("Construct-AI Equipment Health Monitor")

    uploaded = st.file_uploader("Upload sensor CSV", type=["csv"])

    if uploaded is None:
        st.info("Upload a CSV with the equipment sensor columns to get predictions.")
        st.stop()

    df = pd.read_csv(uploaded)
    st.write("Input preview", df.head())

    try:
        from src.validation import validate_input
        validate_input(df)
    except Exception as exc:
        st.error(f"Invalid input: {exc}")
        st.stop()

    failure_model, anomaly_model, scaler, feature_cols = load_models()

    labels, proba = predict(df)
    result = df.copy()
    result["predicted_failure"] = labels
    if proba is not None:
        result["failure_probability"] = proba

    features = add_features(df.copy())
    Xs = scaler.transform(features[feature_cols])
    anomaly_flags = anomaly_model.predict(Xs)
    result["anomaly"] = anomaly_flags == -1

    st.write("Predictions", result)
    st.download_button(
        "Download results CSV",
        result.to_csv(index=False).encode("utf-8"),
        file_name="predictions.csv",
        mime="text/csv",
    )


if __name__ == "__main__":
    main()
