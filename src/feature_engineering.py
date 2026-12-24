"""Feature engineering for equipment sensor data."""

import bisect
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from .data_loader import load_maintenance
except ImportError:
    try:
        from src.data_loader import load_maintenance
    except ImportError:
        try:
            from data_loader import load_maintenance
        except ImportError:
            load_maintenance = None

SENSOR_COLUMNS = [
    "engine_temperature",
    "oil_temperature",
    "hydraulic_pressure",
    "vibration",
    "engine_rpm",
    "fuel_consumption",
]


def add_features(df, maintenance_df=None):
    """Return a copy of df with extra engineered features.

    Includes row-wise features plus time-based features computed per machine
    when ``machine_id`` is available (rolling means/stds, first differences,
    and hours since the last maintenance service).
    """
    df = df.copy()

    # Row-wise features.
    df["temp_diff"] = df["engine_temperature"] - df["oil_temperature"]
    df["vibration_per_rpm"] = df["vibration"] / (df["engine_rpm"].abs() + 1.0)
    df["rpm_per_hour"] = df["engine_rpm"] / (df["operating_hours"] + 1.0)

    # Time-based features need operating_hours.
    if "operating_hours" not in df.columns:
        return df

    window = 5
    df["_orig_order"] = range(len(df))

    sort_keys = []
    if "machine_id" in df.columns:
        sort_keys.append("machine_id")
    sort_keys.append("operating_hours")
    df = df.sort_values(sort_keys, kind="mergesort").reset_index(drop=True)

    if "machine_id" in df.columns:
        grouper = df.groupby("machine_id", sort=False, dropna=False)
    else:
        grouper = None

    for col in SENSOR_COLUMNS:
        if col not in df.columns:
            continue
        if grouper is not None:
            df[f"{col}_roll_mean_{window}"] = grouper[col].transform(
                lambda s: s.rolling(window, min_periods=1).mean()
            )
            df[f"{col}_roll_std_{window}"] = grouper[col].transform(
                lambda s: s.rolling(window, min_periods=1).std().fillna(0.0)
            )
            df[f"{col}_diff_1"] = grouper[col].transform(
                lambda s: s.diff().fillna(0.0)
            )
        else:
            df[f"{col}_roll_mean_{window}"] = (
                df[col].rolling(window, min_periods=1).mean()
            )
            df[f"{col}_roll_std_{window}"] = (
                df[col].rolling(window, min_periods=1).std().fillna(0.0)
            )
            df[f"{col}_diff_1"] = df[col].diff().fillna(0.0)

    # Time since last service (maintenance record).
    if maintenance_df is None:
        try:
            maintenance_df = load_maintenance() if load_maintenance is not None else None
        except Exception:
            maintenance_df = None

    if (
        maintenance_df is not None
        and "machine_id" in df.columns
        and "machine_id" in maintenance_df.columns
        and "failure_operating_hours" in maintenance_df.columns
    ):
        # Pre-sort failure hours per machine for fast lookup.
        failure_hours_by_machine = {}
        clean_maint = maintenance_df.dropna(
            subset=["machine_id", "failure_operating_hours"]
        )
        for mid, group in clean_maint.groupby("machine_id", dropna=False):
            failure_hours_by_machine[mid] = sorted(
                float(x) for x in group["failure_operating_hours"].tolist()
            )

        values = []
        for _, row in df.iterrows():
            mid = row["machine_id"]
            h = float(row["operating_hours"])
            fails = failure_hours_by_machine.get(mid, [])
            idx = bisect.bisect_right(fails, h) - 1
            if idx >= 0:
                values.append(float(h - fails[idx]))
            else:
                values.append(float(h))
        df["hours_since_last_service"] = values
    else:
        df["hours_since_last_service"] = df["operating_hours"].astype(float)

    # Restore original row order.
    df = df.sort_values("_orig_order", kind="mergesort").reset_index(drop=True)
    df = df.drop(columns=["_orig_order"])
    return df


def get_feature_columns(df):
    """Feature columns to use for modeling (excludes target and ids)."""
    exclude = {"failure", "machine_id", "_orig_order"}
    return [c for c in df.columns if c not in exclude]
