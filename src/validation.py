"""Input validation for equipment sensor data."""

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = [
    "engine_temperature",
    "oil_temperature",
    "hydraulic_pressure",
    "vibration",
    "engine_rpm",
    "fuel_consumption",
    "operating_hours",
]

NON_NEGATIVE_COLUMNS = [
    "engine_temperature",
    "oil_temperature",
    "hydraulic_pressure",
    "vibration",
    "engine_rpm",
    "fuel_consumption",
    "operating_hours",
]


def validate_input(df):
    """Validate a dataframe of equipment sensor readings.

    Returns a validated copy of ``df``. Raises ``TypeError`` or ``ValueError``
    when the input is missing required columns or contains invalid values.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    df = df.copy()

    if df.empty:
        raise ValueError("Input dataframe is empty.")

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    for col in REQUIRED_COLUMNS:
        if not pd.api.types.is_numeric_dtype(df[col]):
            try:
                df[col] = pd.to_numeric(df[col], errors="raise")
            except (ValueError, TypeError):
                raise ValueError(f"Column '{col}' must be numeric.")

    if df[REQUIRED_COLUMNS].isna().any().any():
        raise ValueError("Input contains missing values in required columns.")

    if not np.isfinite(df[REQUIRED_COLUMNS].to_numpy(dtype=float)).all():
        raise ValueError("Input contains non-finite values.")

    for col in NON_NEGATIVE_COLUMNS:
        if (df[col] < 0).any():
            raise ValueError(f"Column '{col}' must be non-negative.")

    return df


# Backwards/alternate friendly aliases.
validate_sensor_data = validate_input
validate_dataframe = validate_input