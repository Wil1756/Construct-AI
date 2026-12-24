"""Feature engineering for equipment sensor data."""

import pandas as pd

def add_features(df):
    """Return a copy of df with extra engineered features."""
    df = df.copy()

    # Temperature gap between engine and oil.
    df["temp_diff"] = df["engine_temperature"] - df["oil_temperature"]

    # Vibration relative to engine speed.
    df["vibration_per_rpm"] = df["vibration"] / (df["engine_rpm"].abs() + 1.0)

    # Simple operating intensity proxy.
    df["rpm_per_hour"] = df["engine_rpm"] / (df["operating_hours"] + 1.0)

    return df


def get_feature_columns(df):
    """Feature columns to use for modeling (excludes target and ids)."""
    exclude = {"failure", "machine_id"}
    return [c for c in df.columns if c not in exclude]
