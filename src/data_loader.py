"""Helpers to load the equipment sensor datasets."""

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "equipment_sensor_data.csv"
MAINTENANCE_PATH = PROJECT_ROOT / "data" / "raw" / "maintenance_records.csv"
CLEAN_PATH = PROJECT_ROOT / "data" / "processed" / "clean-equipment_data.csv"


def load_raw(path=None):
    """Load the raw sensor dataset."""
    path = Path(path) if path else RAW_PATH
    return pd.read_csv(path)


def load_clean(path=None):
    """Load the cleaned sensor dataset."""
    path = Path(path) if path else CLEAN_PATH
    return pd.read_csv(path)


def load_maintenance(path=None):
    """Load the maintenance records."""
    path = Path(path) if path else MAINTENANCE_PATH
    return pd.read_csv(path)
