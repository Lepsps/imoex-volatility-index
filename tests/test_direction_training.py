import numpy as np
import pandas as pd
import pytest

from imoex.direction import train as td


def sample(n=160):
    r = np.resize([-2.0, -1.0, -0.7, 0.7, 1.0, 2.0], n)
    dates = pd.bdate_range("2018-01-03", periods=n + 5)
    df = pd.DataFrame(
        dict(
            as_of_date=dates[:n],
            target_start=dates[1 : n + 1],
            target_end=dates[5:],
            direction=np.where(r > 0, "up", "down"),
            target_return_pct=r,
            ordinal=np.arange(n),
            segment=0,
            rms_20=1.0,
        )
    )
    for k in (1, 5, 20):
        df[f"return_{k}_pct"] = np.sin(np.arange(n) * k)
    for k in (1, 2):
        df[f"up_{k}"] = r >= k
        df[f"down_{k}"] = r <= -k
    return df


@pytest.mark.parametrize("bins", ["binary", "five@1", "five@2", "seven"])
def test_missing_flat_and_prefix_invariance(bins):
    a = sample()
    model = td.fit(a.iloc[:120], "short", dict(C=1), bins)
    v = td.predict(model, a.iloc[120:])
    assert np.allclose(v.p_flat, (1 - v.p_up) * 0.5 / 61)
    assert (v.p_up_2 <= v.p_up_1).all()
    assert np.allclose(v.p_up + v.p_down + v.p_flat, 1)
    assert td.predict(model, a.iloc[120:121]).p_up.iloc[0] == pytest.approx(
        v.p_up.iloc[0]
    )
    with pytest.raises(ValueError):
        td.validate(v.assign(p_down_2=1.1))


def test_baseline_strictly_past():
    a = sample(400)
    b = td.baselines(a, a.iloc[[330]])
    assert b["expanding"].n.iloc[0] == 325
    assert b["last252"].n.iloc[0] == 252
    assert b["last252"].p_up.iloc[0] == 0.5


def test_validation_calibration_and_no_leakage():
    df = sample(400)
    folds = list(td.de.blocks(df, df.iloc[300:], 3))
    preds = td.validate_family(folds, "short", dict(C=1), "binary")
    assert set(preds) == {"raw", "sigmoid"}
    assert len(preds["sigmoid"]) == 100
    df.loc[300:, "target_return_pct"] = -100
    repeat = td.validate_family(
        list(td.de.blocks(df, df.iloc[300:], 3)), "short", dict(C=1), "binary"
    )
    assert preds["sigmoid"].p_up.iloc[0] == repeat["sigmoid"].p_up.iloc[0]


def test_future_prices_never_select_a_new_model(tmp_path, monkeypatch):
    from dataclasses import replace

    from imoex.market.iss import DailyPrice

    rows = [
        DailyPrice(
            day.date(),
            "SNDX",
            3,
            "sample",
            99.0,
            105.0,
            90.0,
            float(100 + 3 * np.sin(i)),
        )
        for i, day in enumerate(pd.bdate_range("2022-01-03", "2025-03-01"))
    ]
    changed = [
        replace(r, open=105.0, close=104.0, low=102.0, high=110.0)
        if r.trade_date.year >= 2025
        else r
        for r in rows
    ]
    monkeypatch.setattr(
        td, "grid", lambda: iter([("short", dict(C=c), "binary") for c in (0.1, 1)])
    )
    a, b = td.dataset(rows), td.dataset(changed)
    original, meta = td.select(a, tmp_path)
    repeated, other = td.select(b, tmp_path)
    assert meta == other
    assert set(meta["validation_events"]) == set(td.de.EVENTS)
    assert td.version_id(meta) != td.version_id(dict(meta, sha256={"calendar": "new"}))
    assert np.array_equal(
        td.predict(original, a.iloc[700:701])[td.PROBS],
        td.predict(repeated, b.iloc[700:701])[td.PROBS],
    )


def test_first_observed_flat():
    history = sample()
    model = td.fit(history.iloc[:120], "short", dict(C=1), "seven")
    first = history.iloc[120:121].assign(direction="flat", target_return_pct=0)
    assert np.isfinite(td.de.scores(td.predict(model, first))["multiclass_log_loss"])


def test_binary_without_down_is_incompatible_for_tails():
    df = sample()
    df.loc[df.direction == "down", "direction"] = "flat"
    with pytest.raises(ValueError, match="Нет обязательного класса"):
        td.fit(df, "short", dict(C=1), "binary")
