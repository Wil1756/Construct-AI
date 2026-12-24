"""Derive failure labels from maintenance records."""

import numpy as np
import pandas as pd


def build_failure_labels(sensor_df, maintenance_df, window=500):
    """Return a copy of sensor_df with a `failure` column.

    A reading is labeled 1 if a maintenance failure for the same machine occurs
    within `window` operating hours after the reading.
    """
    df = sensor_df.reset_index(drop=True).copy()
    labels = np.zeros(len(df), dtype=int)

    for machine_id, group in df.groupby("machine_id"):
        failure_hours = sorted(
            maintenance_df.loc[
                maintenance_df["machine_id"] == machine_id, "failure_operating_hours"
            ].tolist()
        )
        for pos in group.index:
            h = df.loc[pos, "operating_hours"]
            upcoming = [fh for fh in failure_hours if fh > h]
            if upcoming and (upcoming[0] - h) <= window:
                labels[pos] = 1

    df["failure"] = labels
    return df
