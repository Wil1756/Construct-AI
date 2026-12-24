import os
import sys
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import pandas as pd

from src.preprocessing import clean


class TestPreprocessing(unittest.TestCase):
    def test_clean_removes_negatives_and_nulls(self):
        df = pd.DataFrame(
            {
                "engine_temperature": [85.0, 90.0],
                "oil_temperature": [90.0, 95.0],
                "hydraulic_pressure": [180.0, 170.0],
                "vibration": [-1.0, 2.0],
                "engine_rpm": [1800.0, 1700.0],
                "fuel_consumption": [15.0, 14.0],
                "operating_hours": [1000, 2000],
                "failure": [0, 1],
            }
        )
        cleaned = clean(df)
        self.assertFalse((cleaned["vibration"] < 0).any())
        self.assertFalse(cleaned.isnull().any().any())
        self.assertEqual(len(cleaned), 2)

    def test_clean_drops_duplicates(self):
        df = pd.DataFrame(
            {
                "engine_temperature": [85.0, 85.0],
                "oil_temperature": [90.0, 90.0],
                "hydraulic_pressure": [180.0, 180.0],
                "vibration": [2.0, 2.0],
                "engine_rpm": [1800.0, 1800.0],
                "fuel_consumption": [15.0, 15.0],
                "operating_hours": [1000, 1000],
                "failure": [0, 0],
            }
        )
        cleaned = clean(df)
        self.assertEqual(len(cleaned), 1)


if __name__ == "__main__":
    unittest.main()
