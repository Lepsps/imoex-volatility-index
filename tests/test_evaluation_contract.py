from collections import Counter

import pandas as pd
import pytest

from imoex.market.iss import DailyPrice
from imoex.ml import evaluation, features
from imoex.ml.evaluation import split_by_time
from imoex.ml.features import build_supervised, training_history


def test_label_equal_to_first_validation_date_is_purged():
    dates = pd.date_range("2024-01-01", periods=24)
    frame = pd.DataFrame(
        {"as_of_date": dates, "target_end": dates + pd.Timedelta(days=5)}
    )
    split = split_by_time(frame, dates[8], dates[16])
    assert split.train["as_of_date"].iloc[-1] == dates[2]
    assert split.validation["as_of_date"].iloc[-1] == dates[10]
    assert split.test["as_of_date"].iloc[0] == dates[16]


def test_coverage_counts_close_windows_split_membership_and_exclusions_by_year():
    rows, _ = training_history()
    report = evaluation.history_coverage(rows)
    split = split_by_time(build_supervised(rows))
    expected_closes = Counter(row.trade_date.year for row in rows)
    assert report["closes"].to_dict() == expected_closes
    for part in ("train", "validation", "test"):
        expected = getattr(split, part)["as_of_date"].dt.year.value_counts()
        assert report[part].sum() == len(getattr(split, part))
        assert report.loc[expected.index, part].to_dict() == expected.to_dict()
    assert report["usable"].sum() == len(build_supervised(rows))
    assert report["closes"].equals(
        report["usable"] + report["short_lookback"] + report["short_target"]
    )
    assert report["usable"].equals(
        report[["train", "validation", "test", "purged_boundary"]].sum(axis=1)
    )


def test_release_comparison_aligns_targets_and_requires_the_strong_gate():
    dates = pd.date_range("2025-01-01", periods=6)
    active = pd.DataFrame(
        {
            "as_of_date": dates[:5],
            "target_end": dates[:5] + pd.Timedelta(days=5),
            "target_pct": [1.0, 2.0, 2.0, 0.5, 0.8],
            "prediction_pct": [2.0, 2.0, 999, 999, 999],
        }
    )
    candidate = active.copy()
    candidate.loc[0:1, "prediction_pct"] = [1.0, 3.0]
    candidate.loc[2, "target_end"] += pd.Timedelta(days=1)
    candidate.loc[3, "target_pct"] += 0.3
    candidate.loc[4, "as_of_date"] = dates[5]
    baseline = pd.Series(1.0, index=candidate["as_of_date"])

    metrics, counts, passes = evaluation.compare_holdouts(active, candidate, baseline)

    assert counts == {
        "shared_dates": 4,
        "changed_window": 1,
        "changed_fact": 1,
        "aligned": 2,
        "candidate_only": 1,
        "active_only": 1,
    }
    assert metrics.query("slice == 'all'")["rows"].tolist() == [2, 2, 2]
    strong = metrics.query("slice == 'strong'").set_index("method")
    assert strong["rows"].tolist() == [1, 1, 1]
    assert strong.loc["active", "mae_pp"] == 0
    assert strong.loc["candidate", "mae_pp"] == 1
    assert not passes


def test_ewma_uses_past_squared_returns_and_restarts_at_segment_boundary():
    dates = pd.date_range("2025-01-01", periods=5)
    rows = [
        DailyPrice(day.date(), "SNDX", 1, "test", None, None, None, close, segment)
        for day, close, segment in zip(
            dates, [100, 101, 103.02, 50, 52], [0, 0, 0, 1, 1], strict=True
        )
    ]

    estimate = features.ewma_20(rows)

    assert pd.isna(estimate.loc[dates[0]])
    assert estimate.loc[dates[1]] == pytest.approx(1.0)
    assert estimate.loc[dates[2]] == pytest.approx((1 + 6 / 21) ** 0.5)
    assert pd.isna(estimate.loc[dates[3]])
    assert estimate.loc[dates[4]] == pytest.approx(4.0)
    assert estimate.iloc[:3].equals(features.ewma_20(rows[:3]))


def test_archived_ridge_replays_all_windows_on_original_calendar():
    import numpy as np

    from imoex.market.iss import DEFAULT_CALENDAR, read_main_session_calendar
    from imoex.service.forecast import load_release
    from imoex.volatility.train import predict_nonnegative

    original = read_main_session_calendar(
        DEFAULT_CALENDAR.with_name("ridge_calendar.csv")
    )
    rows, _ = training_history(calendar=original)
    test = split_by_time(build_supervised(rows)).test.reset_index(drop=True)
    release = load_release(version="0f87825a829cbb16")
    archived = pd.read_csv(
        release.directory / "test_predictions.csv",
        parse_dates=["as_of_date", "target_end"],
    )
    assert len(archived) == 479
    for name in ("as_of_date", "target_end"):
        assert (test[name] == archived[name]).all()
    for values, field in [
        (test.target_pct, "target_pct"),
        (test.rms_5, "baseline_pct"),
        (
            predict_nonnegative(release.model, test, release.metadata["features"]),
            "prediction_pct",
        ),
    ]:
        np.testing.assert_allclose(values, archived[field], rtol=0, atol=1e-12)
