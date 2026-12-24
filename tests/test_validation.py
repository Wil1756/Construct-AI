import os
import sys
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np
import pandas as pd

from src.preprocessing import REQUIRED_COLUMNS as PREPROCESSING_REQUIRED
from src.predict import REQUIRED_COLUMNS as PREDICT_REQUIRED
from src.validation import NON_NEGATIVE_COLUMNS, REQUIRED_COLUMNS, validate_input


def _valid_df():
    return pd.DataFrame(
        {
            "engine_temperature": [85.0],
            "oil_temperature": [90.0],
            "hydraulic_pressure": [180.0],
            "vibration": [2.0],
            "engine_rpm": [1800.0],
            "fuel_consumption": [15.0],
            "operating_hours": [1000.0],
        }
    )


class TestValidation(unittest.TestCase):
    def test_constants_consistent_across_modules(self):
        self.assertEqual(REQUIRED_COLUMNS, PREPROCESSING_REQUIRED)
        self.assertEqual(REQUIRED_COLUMNS, PREDICT_REQUIRED)
        self.assertEqual(sorted(NON_NEGATIVE_COLUMNS), sorted(REQUIRED_COLUMNS))

    def test_valid_input_returns_copy(self):
        df = _valid_df()
        out = validate_input(df)
        self.assertIsNot(out, df)
        pd.testing.assert_frame_equal(out, df)

    def test_missing_column_raises(self):
        df = _valid_df().drop(columns=["vibration"])
        with self.assertRaises(ValueError):
            validate_input(df)

    def test_non_numeric_raises(self):
        df = _valid_df()
        df["engine_temperature"] = ["not-a-number"]
        with self.assertRaises(ValueError):
            validate_input(df)

    def test_missing_value_raises(self):
        df = _valid_df()
        df.loc[0, "vibration"] = None
        with self.assertRaises(ValueError):
            validate_input(df)

    def test_non_finite_raises(self):
        df = _valid_df()
        df.loc[0, "vibration"] = np.inf
        with self.assertRaises(ValueError):
            validate_input(df)

    def test_negative_value_raises(self):
        for col in NON_NEGATIVE_COLUMNS:
            df = _valid_df()
            df.loc[0, col] = -1.0
            with self.assertRaises(ValueError):
                validate_input(df)

    def test_empty_raises(self):
        df = pd.DataFrame(columns=REQUIRED_COLUMNS)
        with self.assertRaises(ValueError):
            validate_input(df)

    def test_non_dataframe_raises_type_error(self):
        with self.assertRaises(TypeError):
            validate_input([1, 2, 3])

    def test_does_not_mutate_input(self):
        df = _valid_df()
        original = df.copy()
        validate_input(df)
        pd.testing.assert_frame_equal(df, original)


if __name__ == "__main__":
    unittest.main()
