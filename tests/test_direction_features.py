from dataclasses import replace
from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from imoex.market.iss import DailyPrice
from imoex.ml import features
from imoex.ml.features import build_targets


def prices(n=30):
    return [
        DailyPrice(
            date(2024, 1, 1) + timedelta(days=i), "SNDX", 3, "test", 100, 104, 96, 100.0
        )
        for i in range(n)
    ]


@pytest.mark.parametrize(
    "price,sign,flags",
    [
        (98, "down", [0, 0, 1, 1]),
        (99, "down", [0, 0, 1, 0]),
        (99.01, "down", [0, 0, 0, 0]),
        (100, "flat", [0, 0, 0, 0]),
        (100.99, "up", [0, 0, 0, 0]),
        (101, "up", [1, 0, 0, 0]),
        (102, "up", [1, 1, 0, 0]),
    ],
)
def test_exact_boundaries(price, sign, flags):
    rows = prices(6)
    rows[2] = replace(rows[2], close=103)
    rows[-1] = replace(rows[-1], close=price)
    t = features.build_direction_targets(rows)
    assert t.direction.iloc[0] == sign
    assert t.loc[0, ["up_1", "up_2", "down_1", "down_2"]].tolist() == flags
    assert t.direction.iloc[-5:].isna().all()
    assert t.up_1.iloc[-5:].isna().all()
    assert t.target_return_pct.iloc[0] == pytest.approx(price - 100)


def test_segment_break_and_delayed_close():
    from imoex.market.iss import normalize_history

    rows = prices(8)
    days = [r.trade_date for r in rows]
    incomplete = normalize_history(rows[:3] + rows[4:], expected_sessions=days)
    assert features.build_direction_targets(incomplete).target_end.isna().all()
    for data in [
        rows,
        normalize_history(rows, breaks=[days[2]]),
        normalize_history(rows[:3] + rows[4:], calendar={days[3]: False}),
    ]:
        t = features.build_direction_targets(data)
        assert t.target_end.equals(build_targets(data).target_end)
    assert features.build_direction_targets(rows).target_start[0].date() == days[1]
    rows[0] = replace(rows[0], close=101.5)
    rows[5] = replace(rows[5], close=102.515)
    assert features.build_direction_targets(rows).up_1[0]


def test_constant_prefix_and_resets():
    rows = prices(40)
    actual = features.build_direction_features(rows)
    assert actual.return_20_pct.iloc[:20].isna().all()
    assert actual.return_20_pct.iloc[20] == 0
    assert actual.rsi_14.iloc[20] == 50
    assert np.isfinite(actual.iloc[25, 1:].astype(float)).all()
    changed = rows[:26] + [
        replace(r, segment=1, close=102, open=None, low=None, high=None)
        for r in rows[26:]
    ]
    recent = features.build_direction_features(changed)
    pd.testing.assert_frame_equal(actual[:26], recent[:26])
    pd.testing.assert_frame_equal(
        actual[:26], features.build_direction_features(rows[:26])
    )
    assert pd.isna(recent.return_20_pct.iloc[-1])
    assert pd.isna(recent.gap_pct.iloc[-1])


def test_coverage_excludes_future_labels():
    from imoex.ml.evaluation import direction_coverage

    rows = prices(40)
    dates, counts = direction_coverage(
        rows,
        features.build_direction_features(rows),
        features.build_direction_targets(rows),
    )
    assert counts.query("group=='short'").usable.sum() == 15
    assert dates.query("group=='short'").reason.value_counts()["unfinished"] == 5
    assert counts.query("group=='short'").flat.sum() == 15
    assert "direction" not in dates


def test_close_thresholds_and_changed_fact_same_segment():
    rows = prices()
    rows[24] = replace(rows[24], high=100, low=100)
    rows[29] = replace(rows[29], close=101)
    out = features.build_direction_targets(rows, (1, 1.000001))
    assert out.up_1.iloc[24] and not out["up_1.000001"].iloc[24]
    f = features.build_direction_features(rows)
    assert f.close_position.iloc[24] == 0.5
    changed = rows[:25] + [
        replace(r, open=102, high=103, low=95, close=99) for r in rows[25:]
    ]
    pd.testing.assert_frame_equal(
        f[:25], features.build_direction_features(changed)[:25]
    )
    assert features.build_direction_targets(changed).direction.iloc[24] == "down"
