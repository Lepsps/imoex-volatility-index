import pandas as pd
import pytest

from imoex.direction import evaluation as de
from imoex.direction.release import decide, eligible


def measurements(n, ll=-0.01, brier=-0.001, bias=-0.01):
    return {
        "rows": n,
        "events": {
            k: dict(
                delta_log_loss=ll,
                delta_brier=brier,
                bias_lower=bias,
                upper=ll + 0.03,
                count=n // 2,
            )
            for k in de.EVENTS
        },
    }


def test_gate_partial_and_no_guarantees():
    test = measurements(479)
    assert decide(test, measurements(59))["status"] == "insufficient_data"
    fresh = measurements(60)
    fresh["events"]["up_2"]["delta_brier"] = 0.001
    result = decide(test, fresh)
    assert result["status"] == "approved"
    assert result["events"]["up_2"]["status"] == "experimental"
    assert not result["events"]["up"]["stable"]
    for bad in (measurements(60, 0), measurements(60, brier=0.001)):
        assert decide(test, bad)["status"] == "experimental"
    assert (
        decide(measurements(479, bias=0.1), measurements(60, bias=0.2))["status"]
        == "experimental"
    )


def test_reject_version_mixing_and_preserve_order():
    dates = pd.bdate_range("2027-01-11", periods=69)
    df = pd.DataFrame(
        dict(
            as_of_date=dates[:64],
            target_start=dates[1:65],
            target_end=dates[5:],
            recorded_at_utc=dates[:64].tz_localize("UTC"),
            model_version="a",
            origin="shadow",
            actual_return_pct=1.0,
        )
    )
    df.loc[1, "origin"] = "replay"
    df.loc[2, "recorded_at_utc"] = df.recorded_at_utc.iloc[6]
    result = eligible(df.iloc[::-1], "a", "2026-12-01T00:00:00+00:00")
    assert result.index.tolist() == [0, *range(3, 62)]
    df.loc[3, "model_version"] = "b"
    with pytest.raises(ValueError):
        eligible(df, "a", "2026-12-01T00:00:00+00:00")


def test_historical_mode_requires_verified_bundle(tmp_path, monkeypatch):
    from imoex.direction import train as td

    monkeypatch.setattr(
        "sys.argv",
        [
            "train_direction.py",
            "--evaluate",
            "historical",
            "--artifacts",
            str(tmp_path),
        ],
    )
    with pytest.raises(FileNotFoundError):
        td.main()
    assert not (tmp_path / "model.joblib").exists()


def test_validation_rejection_and_exclusions():
    from imoex.direction.release import screening

    validation = {k: {"eligible": k != "up_1"} for k in de.EVENTS}
    verdict = decide(measurements(479), measurements(60), validation)
    assert verdict["events"]["up_1"]["status"] == "experimental"
    days = pd.bdate_range("2027-01-11", periods=69)
    df = pd.DataFrame(
        dict(
            as_of_date=days[:64],
            target_start=days[1:65],
            target_end=days[5:],
            recorded_at_utc=days[:64].tz_localize("UTC"),
            model_version="a",
            origin="shadow",
            actual_return_pct=1.0,
        )
    )
    df.loc[1, "origin"] = "replay"
    df.loc[2, "actual_return_pct"] = None
    labels = screening(df, "a", "2026-12-01T00:00:00+00:00")
    assert labels.value_counts().to_dict() == {
        "selected": 60,
        "extra": 2,
        "pending": 1,
        "replay": 1,
    }


def test_full_fresh_report_freezes_first_sixty(tmp_path, monkeypatch):
    import json
    import sqlite3

    from imoex.direction import release as dr

    days = pd.bdate_range("2027-01-11", periods=69)
    p = json.dumps(
        dict(
            p_up=0.51,
            p_down=0.49,
            p_flat=0.0,
            p_up_1=0.32,
            p_up_2=0.18,
            p_down_1=0.3,
            p_down_2=0.15,
        )
    )
    table = pd.DataFrame(
        dict(
            as_of_date=days[:64].strftime("%Y-%m-%d"),
            target_start=days[1:65].strftime("%Y-%m-%d"),
            target_end=days[5:].strftime("%Y-%m-%d"),
            recorded_at_utc=days[:64].tz_localize("UTC").astype(str),
            model_version="a",
            origin="shadow",
            actual_return_pct=[-2.2, 1.3, 2.1, -0.4] * 16,
            segment=1,
            ordinal=range(64),
            rms_20=1.2,
            signed_prediction=1,
            probabilities=p,
            expanding=p,
            last252=p,
        )
    )
    db = tmp_path / "fresh.db"
    with sqlite3.connect(db) as con:
        table.to_sql("direction_forecasts", con, index=False)
    meta = dict(
        model_version="a",
        regimes=[1.0, 2.0],
        large=2.0,
        baselines={k: "expanding" for k in de.EVENTS},
        validation_events={k: {"eligible": True} for k in de.EVENTS},
    )
    monkeypatch.setattr(dr, "verified", lambda out: (meta, None))
    monkeypatch.setattr(
        dr,
        "check_freeze",
        lambda out, m: {"recorded_at_utc": "2026-12-01T00:00:00+00:00"},
    )
    (tmp_path / "freeze.json").write_text("{}")
    (tmp_path / "test_summary.json").write_text(json.dumps(measurements(479)))
    first = dr.fresh(tmp_path, db)
    assert first["fresh_rows"] == 60 and first["counts"]["extra"] == 4
    assert first["status"] == "experimental" and first["skipped"] == 0
    with sqlite3.connect(db) as con:
        con.execute("DELETE FROM direction_forecasts")
    assert dr.fresh(tmp_path, db) == first
