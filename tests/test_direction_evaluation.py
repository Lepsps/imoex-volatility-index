import numpy as np
import pandas as pd
import pytest

from imoex.direction import evaluation as de


def sample(n=100):
    day = pd.bdate_range("2020-01-01", periods=n + 5)
    return pd.DataFrame(
        dict(
            as_of_date=day[:n],
            target_start=day[1 : n + 1],
            target_end=day[5:],
            ordinal=np.arange(n),
            segment=0,
            direction=np.where(np.arange(n) % 2, "up", "down"),
            target_return_pct=np.where(np.arange(n) % 2, 1.2, -1.2),
            rms_20=1.0,
            p_up=0.5,
            p_down=0.5,
            p_flat=0.0,
            p_up_1=0.4,
            p_up_2=0.2,
            p_down_1=0.4,
            p_down_2=0.2,
        )
    )


def test_nested_control_never_uses_open_windows():
    df = sample(400)
    folds = de.blocks(df, df.iloc[200:], 3)
    for past, control in folds:
        assert past.target_end.max() < control.as_of_date.min()
        assert len(past) == control.index.min() - 5
        for inner, calibration in de.calibration_blocks(past):
            assert inner.target_end.max() < calibration.as_of_date.min()
            assert calibration.target_end.max() < control.as_of_date.min()
    assert not de.can_calibrate("sigmoid", np.r_[np.ones(99), 0])
    assert de.can_calibrate("sigmoid", np.tile([1, 0], 50))
    assert not de.can_calibrate("isotonic", np.tile([1, 0], 100))


def test_alignment_and_metrics():
    df = sample()
    m = de.scores(df)
    assert m["up_log_loss"] == pytest.approx(np.log(2))
    assert m["up_brier"] == 0.25
    assert m["multiclass_brier"] == 0.5
    assert m["up_2_count"] == 0
    assert np.isfinite(de.scores(df.assign(p_up=1.0, p_down=0.0))["up_log_loss"])
    for changed in [
        df.assign(target_end=df.as_of_date),
        df.assign(target_return_pct=0),
        pd.concat([df, df.iloc[:1]]),
    ]:
        with pytest.raises(ValueError):
            de.require_aligned(df, changed)
    with pytest.raises(ValueError):
        de.require_aligned(df, df.iloc[1:])
    bins = de.reliability(df, "up")
    assert sum(x["rows"] for x in bins) == len(df)
    assert any(x["frequency"] is None for x in bins)
    assert de.scores(df.iloc[::2])["up_recall"] is None


def test_paired_blocks_repeat_and_respect_gaps():
    df = sample()
    df.loc[52:, "segment"] = 1
    diffs = de.paired(df, df, "up", repeats=32)
    assert diffs == de.paired(df, df, "up", repeats=32)
    assert diffs["log_loss"]["upper"] == 0.0
    assert de.paired(df.head(4), df.head(4), "up")["log_loss"] is None
    assert not any(b[0] < 52 <= b[-1] for b in de.time_blocks(df, 10))
    for _, part in de.strides(df):
        assert (part.ordinal.diff().dropna() >= 5).all()


def test_short_segment_and_conflicting_event_flag():
    df = sample(20)
    df.loc[12:, "segment"] = 1
    assert de.paired(df, df, "up", size=10)["log_loss"] is None
    with pytest.raises(ValueError):
        de.paired(df, df.assign(up_1=False), "up_1")
    with pytest.raises(ValueError):
        de.event_values(df.assign(target_return_pct=np.nan), "up_1")


def test_centered_bootstrap_and_diagnostics():
    df = sample(60).assign(direction="up")
    p = np.full(60, 0.6)
    p[[0, -1]] = 0.002
    ci = de.paired(df.assign(p_up=p), df, "up")["log_loss"]
    assert ci["upper"] > 0
    other = df.iloc[:-1].copy()
    other.loc[2, "target_end"] = other.target_end.iloc[4]
    other.loc[3, "target_return_pct"] = 99.0
    with pytest.raises(ValueError, match=r"missing=1.*windows=1.*facts=1"):
        de.require_aligned(df, other)
