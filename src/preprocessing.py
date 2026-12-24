"""Cleaning steps for the equipment sensor data."""

from pathlib import Path

import pandas as pd

from .data_loader import load_maintenance, load_raw, PROJECT_ROOT
from .labeling import build_failure_labels
from .validation import (
    NON_NEGATIVE_COLUMNS,
    REQUIRED_COLUMNS,
    validate_input,
)

SENSOR_COLUMNS = list(REQUIRED_COLUMNS)
NON_NEGATIVE_COLUMNS = list(NON_NEGATIVE_COLUMNS)
REQUIRED_COLUMNS = list(REQUIRED_COLUMNS)
TARGET_COLUMN = "failure"
validate_sensor_data = validate_input
validate_dataframe = validate_input
CLEAN_PATH = PROJECT_ROOT / "data" / "processed" / "clean-equipment_data.csv"


def clean(df):
    """Return a cleaned copy of the raw dataframe."""
    df = df.copy()

    # Remove exact duplicate rows.
    df = df.drop_duplicates().reset_index(drop=True)

    # Vibration cannot be negative; clip instead of dropping rows.
    if "vibration" in df.columns:
        df["vibration"] = df["vibration"].clip(lower=0)

    # Clip other sensors that cannot be negative (defensive).
    for col in SENSOR_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").clip(lower=0)

    # Fill missing sensor values with the column median.
    for col in SENSOR_COLUMNS:
        if col in df.columns and df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    # Drop rows with missing target.
    if TARGET_COLUMN in df.columns:
        df = df.dropna(subset=[TARGET_COLUMN])

    return df


def save_clean(df, path=None):
    path = Path(path) if path else CLEAN_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def main():
    df = load_raw()
    cleaned = clean(df)
    try:
        maintenance = load_maintenance()
        cleaned = build_failure_labels(cleaned, maintenance)
    except FileNotFoundError:
        pass
    out = save_clean(cleaned)
    print(f"Saved cleaned dataset to: {out}")
    print(f"Rows: {len(cleaned)}")


if __name__ == "__main__":
    main()
