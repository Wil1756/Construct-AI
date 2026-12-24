"""Evaluate the saved failure-prediction model."""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_loader import load_maintenance
from src.feature_engineering import add_features
from src.labeling import build_failure_labels
from src.preprocessing import clean, load_raw

MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"


def main():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    model = joblib.load(MODELS_DIR / "failure_model.joblib")
    scaler = joblib.load(MODELS_DIR / "scaler.joblib")
    feature_cols = json.loads((MODELS_DIR / "feature_columns.json").read_text())

    # Load tuned threshold if available.
    threshold = 0.5
    for name in ("threshold.json", "decision_threshold.json"):
        p = MODELS_DIR / name
        if p.exists():
            try:
                d = json.loads(p.read_text())
                if isinstance(d, dict):
                    for key in ("threshold", "decision_threshold", "value"):
                        if key in d:
                            threshold = float(d[key])
                            break
                else:
                    threshold = float(d)
            except (ValueError, TypeError, json.JSONDecodeError):
                pass
            break

    test_path = ROOT / "data" / "processed" / "test.csv"
    if test_path.exists():
        test_df = pd.read_csv(test_path)
    else:
        df = clean(load_raw())
        try:
            df = build_failure_labels(df, load_maintenance())
        except FileNotFoundError:
            pass
        df = add_features(df)
        from sklearn.model_selection import train_test_split
        X = df[feature_cols]
        y = df["failure"].astype(int)
        _, X_test, _, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        test_df = X_test.copy()
        test_df["failure"] = y_test.values

    X_test = test_df[feature_cols]
    y_test = test_df["failure"].astype(int)

    X_test_s = scaler.transform(X_test)
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_test_s)[:, 1]
        pred = (proba >= threshold).astype(int)
    else:
        pred = model.predict(X_test_s)

    metrics = {
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision": float(precision_score(y_test, pred, zero_division=0)),
        "recall": float(recall_score(y_test, pred, zero_division=0)),
        "f1": float(f1_score(y_test, pred, zero_division=0)),
    }
    print(json.dumps(metrics, indent=2))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, pred))

    # Feature importance.
    if hasattr(model, "feature_importances_"):
        imp = pd.DataFrame(
            {"feature": feature_cols, "importance": model.feature_importances_}
        ).sort_values("importance", ascending=False)
        imp.to_csv(REPORTS_DIR / "feature_importance.csv", index=False)
        print("Saved feature importance.")

    # SHAP summary.
    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_test_s)
        if isinstance(shap_values, list):
            shap_values = shap_values[1] if len(shap_values) > 1 else shap_values[0]
        shap_values = np.asarray(shap_values)
        if shap_values.ndim == 3:
            shap_values = shap_values[:, :, 1]
        mean_abs = np.abs(shap_values).mean(axis=0)
        shap_df = pd.DataFrame(
            {"feature": feature_cols, "mean_abs_shap": mean_abs}
        ).sort_values("mean_abs_shap", ascending=False)
        shap_df.to_csv(REPORTS_DIR / "shap_importance.csv", index=False)
        print("Saved SHAP importance.")
    except Exception as exc:
        print(f"SHAP skipped: {exc}")


if __name__ == "__main__":
    main()
