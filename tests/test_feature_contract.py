import unittest
from datetime import date, timedelta

from features import build_features
from moex_data import DailyPrice


class FeatureContract(unittest.TestCase):
    def test_longest_window_needs_twenty_three_closes(self):
        rows = [
            DailyPrice(
                date(2024, 1, 1) + timedelta(days=day),
                "SNDX",
                3,
                "test",
                100.0,
                100.0,
                100.0,
                100.0,
            )
            for day in range(23)
        ]
        result = build_features(rows)
        self.assertTrue(result["rms_22"].iloc[:22].isna().all())
        self.assertEqual(result["rms_22"].iloc[22], 0.0)
