import math
import unittest
from dataclasses import replace

import pandas as pd
from pandas.testing import assert_frame_equal

from imoex.market.iss import DailyPrice
from imoex.ml.features import build_features, build_supervised, build_targets


def history(closes):
    days = pd.bdate_range("2024-01-08", periods=len(closes))
    return [
        DailyPrice(day.date(), "SNDX", 3, "test", close, close + 2, close - 2, close)
        for day, close in zip(days, closes, strict=True)
    ]


class StageTwoFeatures(unittest.TestCase):
    def test_alternating_one_percent_returns_have_one_percent_target(self):
        rows = history([100, 101, 99.99, 100.9899, 99.980001, 100.97980101])
        targets = build_targets(rows)

        self.assertAlmostEqual(targets.iloc[0]["target_pct"], 1.0)
        self.assertEqual(targets.iloc[0]["target_end"], pd.Timestamp("2024-01-15"))
        self.assertTrue(
            targets.iloc[-5:][["target_end", "target_pct"]].isna().all().all()
        )

    def test_zero_volatility_stays_usable_without_ohlc(self):
        rows = history([100] * 28)
        rows[22] = replace(rows[22], open=None, high=None, low=None)
        examples = build_supervised(rows)

        self.assertEqual(len(examples), 1)
        example = examples.iloc[0]
        self.assertEqual(example["as_of_date"], pd.Timestamp(rows[22].trade_date))
        self.assertEqual(example["target_end"], pd.Timestamp(rows[27].trade_date))
        for name in ("abs_return_1", "rms_5", "rms_20", "rms_22", "target_pct"):
            self.assertEqual(example[name], 0.0)
        self.assertTrue(example[["range_pct", "gap_pct"]].isna().all())

    def test_current_session_ohlc_and_close_use_previous_session_close(self):
        rows = history([100] * 22 + [101])
        rows[-1] = replace(rows[-1], open=99, high=103, low=98)
        current = build_features(rows).iloc[-1]

        self.assertAlmostEqual(current["abs_return_1"], 1.0)
        self.assertAlmostEqual(current["rms_5"], 1 / math.sqrt(5))
        self.assertAlmostEqual(current["rms_20"], 1 / math.sqrt(20))
        self.assertAlmostEqual(current["rms_22"], 1 / math.sqrt(22))
        self.assertAlmostEqual(current["range_pct"], 5.0)
        self.assertAlmostEqual(current["gap_pct"], -1.0)

    def test_gap_resets_return_windows_and_blocks_targets_spanning_it(self):
        rows = history([100] * 30 + [200] * 30)
        rows[30:] = [replace(row, segment=1) for row in rows[30:]]
        features = build_features(rows)
        targets = build_targets(rows)

        self.assertTrue(features.iloc[30].drop("as_of_date").isna().all())
        self.assertTrue(features["rms_22"].iloc[30:52].isna().all())
        self.assertEqual(features["rms_22"].iloc[52], 0.0)
        self.assertTrue(
            targets.iloc[25:30][["target_end", "target_pct"]].isna().all().all()
        )
        self.assertEqual(
            targets["target_end"].iloc[24], pd.Timestamp(rows[29].trade_date)
        )
        self.assertEqual(targets["target_pct"].iloc[30], 0.0)
        examples = build_supervised(rows)
        self.assertEqual(
            examples["as_of_date"].tolist(),
            [
                pd.Timestamp(rows[index].trade_date)
                for index in (22, 23, 24, 52, 53, 54)
            ],
        )

    def test_future_prices_change_target_and_leave_prefix_features_identical(self):
        rows = history(list(range(100, 130)))
        changed = [
            *rows[:23],
            *(replace(row, close=200, high=202) for row in rows[23:]),
        ]
        prefix = build_features(rows[:23])

        assert_frame_equal(prefix, build_features(rows).iloc[:23])
        assert_frame_equal(prefix, build_features(changed).iloc[:23])
        self.assertGreater(
            build_targets(changed)["target_pct"].iloc[22],
            build_targets(rows)["target_pct"].iloc[22],
        )

    def test_rejects_a_segment_identifier_reused_after_a_gap(self):
        rows = history([100, 101, 102])
        rows[1] = replace(rows[1], segment=1)

        for build in (build_features, build_targets):
            with self.subTest(function=build.__name__):
                with self.assertRaises(ValueError):
                    build(rows)
