from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import date

import pandas as pd
import pytest

from imoex.direction import service as ds
from imoex.direction import train as td
from imoex.service import forecast


@pytest.fixture
def candidate():
    rows = forecast.training_history()[0][:300]
    training = td.dataset(rows).dropna()
    model = td.fit(training, "short", dict(C=1), "binary")
    return ds.Bundle("a" * 16, model, [], {"up_1", "down_1", "up_2", "down_2"})


def test_dual_facts_are_revised_atomically(tmp_path, candidate):
    db = tmp_path / "test.sqlite3"
    forecast.initialize(db)
    rows = forecast.history(db)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: ds.publish(db, candidate), range(2)))
    assert results[0] == results[1]
    quote = rows[-1]
    new = [
        replace(quote, trade_date=day.date())
        for day in pd.bdate_range("2026-11-30", periods=5)
    ]

    def deliver():
        return forecast.refresh_history(
            db,
            today=new[-1].trade_date,
            fetch=lambda start, end, **kw: [
                r for r in rows + new if start <= r.trade_date <= end
            ],
        )

    assert deliver().added == 5
    log = ds.public_log(db)
    assert len(log) == 1 and log[0]["actual_return_pct"] == 0
    new[1] = replace(new[1], close=2350)
    deliver()
    assert ds.public_log(db) == log
    new[-1] = replace(new[-1], close=2340)
    deliver()
    assert ds.public_log(db)[0]["actual_return_pct"] < 0
    rows[-1] = replace(quote, close=2340)
    deliver()
    assert ds.public_log(db) == log
    forecast.initialize(db)
    assert ds.public_log(db) == log


def test_private_records_never_in_public_log(tmp_path, candidate):
    db = tmp_path / "db"
    forecast.initialize(db)
    ds.publish(db, candidate, origin="shadow")
    assert ds.public_log(db) == []
    ds.publish(db, candidate)
    assert len(ds.public_log(db)) == 1
    assert ds.public_log(db)[0]["evaluation_status"] == "pending"


def test_api_keeps_primary_and_never_exposes_shadow(tmp_path, monkeypatch, candidate):
    from fastapi.testclient import TestClient

    from app import create_app

    db = tmp_path / "app.db"
    with TestClient(create_app(db, offline=True, show_experiment=False)) as client:
        response = client.get("/api/dashboard").json()
        assert response["direction"] is None
        ds.publish(db, candidate, origin="shadow")
        assert client.get("/api/dashboard").json()["direction_published"] == []
        monkeypatch.setattr(ds, "from_pointer", lambda root: candidate)
        payload = client.get("/api/dashboard").json()
        assert payload["direction"]["as_of_date"] == payload["forecast"]["as_of_date"]
        assert payload["direction"]["horizon"] == 5
        assert payload["direction_published"][0]["actual_return_pct"] is None
        monkeypatch.setattr(ds, "from_pointer", lambda root: 1 / 0)
        failed = client.get("/api/dashboard").json()
        assert failed["forecast"] == payload["forecast"]
        assert (
            failed["direction"] is None
            and failed["direction_published"] == payload["direction_published"]
        )


def test_rollback_of_price_and_both_facts(tmp_path, candidate):
    import sqlite3

    db = tmp_path / "both.db"
    forecast.initialize(db)
    before = forecast.history(db)
    forecast.current_forecast(db, forecast.load_release())
    ds.publish(db, candidate)
    new = [
        replace(before[-1], trade_date=d.date())
        for d in pd.bdate_range("2026-11-30", periods=5)
    ]
    with forecast.store(db) as conn, conn:
        conn.execute(
            "CREATE TRIGGER stop_write BEFORE INSERT ON refresh_state BEGIN SELECT RAISE(ABORT,'rollback'); END"
        )
    with pytest.raises(sqlite3.IntegrityError):
        forecast.refresh_history(
            db, today=new[-1].trade_date, fetch=lambda *a, **kw: before[-25:] + new
        )
    assert forecast.history(db) == before
    assert ds.public_log(db)[0]["actual_return_pct"] is None
    assert forecast.forecast_log(db).iloc[0].completed == 0


def test_bad_version_keeps_pointer_and_optional_thresholds(
    tmp_path, monkeypatch, candidate
):
    import json
    from dataclasses import replace

    checked = replace(candidate, permitted={"up_1"})
    monkeypatch.setattr(ds, "load_bundle", lambda *a, **k: checked)
    ds.activate(tmp_path, candidate.version)
    with pytest.raises(ValueError):
        ds.activate(tmp_path, "b" * 16)
    assert (
        json.loads((tmp_path / "active_model.json").read_text())["model_version"]
        == candidate.version
    )
    db = tmp_path / "demo.db"
    forecast.initialize(db)
    thresholds = ds.publish(db, checked)["thresholds"]
    assert len(thresholds) == 1 and thresholds[0]["p_down_at_least_threshold"] is None


def test_offline_never_reserves_a_live_day_and_late_insert_reindexes(
    tmp_path, candidate
):
    db = tmp_path / "test.sqlite3"
    forecast.initialize(db)
    ds.publish(db, candidate, origin="offline")
    with forecast.store(db) as conn:
        assert (
            conn.execute("select count(*) from direction_forecasts").fetchone()[0] == 0
        )
    ds.publish(db, candidate, origin="shadow")
    rows = forecast.history(db)
    future = [
        replace(rows[-1], trade_date=d.date())
        for d in pd.bdate_range("2026-11-30", periods=5)
    ]
    with forecast.store(db) as conn, conn:
        ds.update_outcomes(conn, rows + future, None)
        extra = replace(rows[0], trade_date=date(2015, 1, 2))
        ds.update_outcomes(conn, [extra] + rows + future, {"2015-01-02"})
        assert conn.execute("select ordinal from direction_forecasts").fetchone()[
            0
        ] == len(rows)


def test_journal_displays_same_reference_as_stored(tmp_path, candidate):
    db = tmp_path / "ref.sqlite3"
    forecast.initialize(db)
    ds.publish(db, candidate)
    row = ds.public_log(db)[0]
    assert 0 < row["reference_up"] < 1 and 0 < row["reference_down"] < 1
    assert row["method"] == "logistic"


def test_demo_mode_has_reference_and_never_uses_public_db(
    tmp_path, monkeypatch, candidate
):
    import app

    monkeypatch.setattr(app, "ROOT", tmp_path)
    root = tmp_path / "runtime/direction-work"
    root.mkdir(parents=True)
    (root / "candidate.json").write_text('{"model_version":"aaaaaaaaaaaaaaaa"}')
    assert app.create_demo().title
    assert not (tmp_path / "runtime/forecast.sqlite3").exists()


def test_release_switch_and_rollback_preserve_predictions(
    tmp_path, candidate, monkeypatch
):
    db = tmp_path / "rollback.sqlite3"
    forecast.initialize(db)
    ridge = forecast.load_release()
    current = forecast.current_forecast(db, ridge)
    other = replace(candidate, version="b" * 16)
    versions = {v.version: v for v in [candidate, other]}
    monkeypatch.setattr(ds, "load_bundle", lambda folder, *a: versions[folder.name])
    for version in (candidate.version, other.version, candidate.version):
        ds.activate(tmp_path, version)
        bundle = ds.from_pointer(tmp_path)
        assert bundle.version == version
        ds.publish(db, bundle)
        if len(ds.public_log(db)) == 1:
            original = ds.public_log(db)[0]
    assert len(ds.public_log(db)) == 2
    assert ds.public_log(db)[0] == original
    assert forecast.current_forecast(db, ridge) == current
    assert len(forecast.forecast_log(db)) == 1


def test_packaged_demo_works_without_runtime_and_does_not_activate(
    tmp_path, monkeypatch
):
    from fastapi.testclient import TestClient

    import app

    # A fresh checkout contains the candidate but no database or shadow journal.
    monkeypatch.setattr(app, "ROOT", tmp_path)
    assert not (tmp_path / "runtime").exists()
    with TestClient(app.create_demo()) as client:
        response = client.get("/api/dashboard")
        assert response.status_code == 200
        payload = response.json()
        assert payload["offline"] and payload["direction_status"] == "experimental"
        assert payload["direction"]["model_version"] == "bdcdac32c4c9b19d"
        assert payload["direction"]["as_of_date"] == payload["forecast"]["as_of_date"]
        assert payload["direction"]["thresholds"] == []
        assert len(payload["direction_history"]) == 479
        assert payload["direction_published"] == []
    assert not (tmp_path / "runtime" / "forecast.sqlite3").exists()
    with pytest.raises(ValueError, match="подтверждения допуска"):
        ds.load_bundle(ds.DEFAULT / "bdcdac32c4c9b19d")


def test_packaged_candidate_rejects_source_drift(tmp_path, monkeypatch):
    from imoex.direction import release

    hashes = td.source_hashes()
    hashes["imoex/ml/features.py"] = "0" * 64
    monkeypatch.setattr(td, "source_hashes", lambda: hashes)
    with pytest.raises(ValueError, match="Код расчёта изменился"):
        release.verified(ds.DEFAULT / "bdcdac32c4c9b19d")


def test_experimental_view_recalculates_without_reading_private_probabilities(
    tmp_path, candidate
):
    import json

    db = tmp_path / "shadow.db"
    forecast.initialize(db)
    original = ds.publish(db, candidate, origin="shadow")
    with forecast.store(db) as sql, sql:
        values = json.loads(
            sql.execute("select probabilities from direction_forecasts").fetchone()[0]
        )
        values.update(p_up=1.0, p_down=0.0, p_flat=0.0, p_down_1=0.0, p_down_2=0.0)
        sql.execute(
            "update direction_forecasts set probabilities=?", (json.dumps(values),)
        )
        result = ds.dashboard(sql, original["as_of_date"], candidate, True)
        assert result["direction"]["p_up"] == pytest.approx(original["p_up"])
        assert result["direction_published"] == []
        assert (
            sql.execute("select published_at_utc from direction_forecasts").fetchone()[
                0
            ]
            is None
        )
