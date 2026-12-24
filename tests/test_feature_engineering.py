import os
import sys
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import pandas as pd

from src.feature_engineering import add_features


def _machine_df():
    return pd.DataFrame(
        {
            "machine_id": [1, 1, 1, 1, 1, 1],
            "engine_temperature": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
            "oil_temperature": [10.0] * 6,
            "hydraulic_pressure": [100.0] * 6,
            "vibration": [1.0] * 6,
            "engine_rpm": [1000.0] * 6,
            "fuel_consumption": [10.0] * 6,
            "operating_hours": [100, 200, 300, 400, 500, 600],
        }
    )


class TestFeatureEngineering(unittest.TestCase):
    def test_rolling_mean_window(self):
        df = _machine_df()
        out = add_features(df, maintenance_df=pd.DataFrame(
            {"machine_id": [], "failure_operating_hours": []}
        ))
        # 5th reading (index 4) rolling mean of first 5 temps = 30
        self.assertAlmostEqual(
            out.loc[4, "engine_temperature_roll_mean_5"], 30.0, places=6
        )
        # 6th reading rolling mean of last 5 temps = 40
        self.assertAlmostEqual(
            out.loc[5, "engine_temperature_roll_mean_5"], 40.0, places=6
        )

    def test_first_difference_trend(self):
        df = _machine_df()
        out = add_features(df, maintenance_df=pd.DataFrame(
            {"machine_id": [], "failure_operating_hours": []}
        ))
        self.assertAlmostEqual(out.loc[3, "engine_temperature_diff_1"], 10.0, places=6)
        self.assertAlmostEqual(out.loc[0, "engine_temperature_diff_1"], 0.0, places=6)

    def test_row_order_preserved_after_shuffle(self):
        df = _machine_df()
        shuffled = df.sample(frac=1, random_state=42).reset_index(drop=True)
        out = add_features(shuffled, maintenance_df=pd.DataFrame(
            {"machine_id": [], "failure_operating_hours": []}
        ))
        # Output rows should match shuffled input order.
        self.assertEqual(
            out["operating_hours"].tolist(), shuffled["operating_hours"].tolist()
        )

    def test_rolling_uses_time_order_not_input_order(self):
        df = _machine_df()
        # Reverse input order; rolling should still follow operating_hours.
        reversed_df = df.iloc[::-1].reset_index(drop=True)
        out = add_features(reversed_df, maintenance_df=pd.DataFrame(
            {"machine_id": [], "failure_operating_hours": []}
        ))
        # The row with operating_hours 600 should have rolling mean 40 (last 5).
        row = out[out["operating_hours"] == 600].iloc[0]
        self.assertAlmostEqual(row["engine_temperature_roll_mean_5"], 40.0, places=6)

    def test_hours_since_last_service(self):
        df = _machine_df()
        maint = pd.DataFrame(
            {"machine_id": [1, 1], "failure_operating_hours": [250, 550]}
        )
        out = add_features(df, maintenance_df=maint)
        # reading at 300h: last service at 250h -> 50h
        row = out[out["operating_hours"] == 300].iloc[0]
        self.assertAlmostEqual(row["hours_since_last_service"], 50.0, places=6)
        # reading at 100h: no prior service -> 100h
        row = out[out["operating_hours"] == 100].iloc[0]
        self.assertAlmostEqual(row["hours_since_last_service"], 100.0, places=6)

    def test_no_nan_values(self):
        df = _machine_df()
        out = add_features(df, maintenance_df=pd.DataFrame(
            {"machine_id": [], "failure_operating_hours": []}
        ))
        self.assertFalse(out.isna().any().any())

    def test_single_group_without_machine_id(self):
        df = _machine_df().drop(columns=["machine_id"])
        out = add_features(df, maintenance_df=None)
        self.assertIn("engine_temperature_roll_mean_5", out.columns)
        self.assertEqual(len(out), 6)


if __name__ == "__main__":
    unittest.main()
