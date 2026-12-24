"""Train a baseline failure-prediction model."""

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.feature_engineering import add_features, get_feature_columns
from src.data_loader import load_maintenance
from src.labeling import build_failure_labels
from src.preprocessing import clean, load_raw, save_clean

MODELS_DIR = ROOT / "models"
PROCESSED_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "reports"


def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # Always rebuild cleaned data from raw so it stays in sync.
    df = clean(load_raw())
    try:
        maintenance = load_maintenance()
        df = build_failure_labels(df, maintenance)
    except FileNotFoundError:
        pass
    save_clean(df)

    df = add_features(df)

    feature_cols = get_feature_columns(df)
    X = df[feature_cols]
    y = df["failure"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    model = RandomForestClassifier(
        n_estimators=200, random_state=42, class_weight="balanced"
    )
    model.fit(X_train_s, y_train)

    pred = model.predict(X_test_s)
    metrics = {
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision": float(precision_score(y_test, pred, zero_division=0)),
        "recall": float(recall_score(y_test, pred, zero_division=0)),
        "f1": float(f1_score(y_test, pred, zero_division=0)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
    }

    # Save artifacts.
    joblib.dump(model, MODELS_DIR / "failure_model.joblib")
    joblib.dump(scaler, MODELS_DIR / "scaler.joblib")
    (MODELS_DIR / "feature_columns.json").write_text(json.dumps(feature_cols, indent=2))

    # Save splits for reproducibility.
    train_df = X_train.copy()
    train_df["failure"] = y_train.values
    test_df = X_test.copy()
    test_df["failure"] = y_test.values
    train_df.to_csv(PROCESSED_DIR / "train.csv", index=False)
    test_df.to_csv(PROCESSED_DIR / "test.csv", index=False)

    # Save metrics.
    pd.DataFrame([metrics]).to_csv(REPORTS_DIR / "model_results.csv", index=False)

    # Train and save an anomaly model (unsupervised) on normal rows only.
    normal_mask = y_train.values == 0
    anomaly = IsolationForest(
        n_estimators=200, contamination=0.15, random_state=42
    )
    anomaly.fit(X_train_s[normal_mask])
    joblib.dump(anomaly, MODELS_DIR / "anomaly_model.joblib")

    print("Training complete.")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
