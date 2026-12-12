from dataclasses import replace
from datetime import date, datetime, timedelta

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pandas.testing import assert_frame_equal

from app import create_app
from imoex.service import forecast
from imoex.service.forecast import (
    forecast_log,
    history,
    initialize,
    load_release,
    refresh_history,
    store,
)


def open_dashboard(database):
    with TestClient(create_app(database=database, offline=True)) as client:
        response = client.get("/api/dashboard")
        response.raise_for_status()
        assert response.headers["Cache-Control"] == "no-store"
        assert client.post("/api/refresh").status_code == 409
        return response.json()


def test_historical_points_match_predictions_used_on_holdout_dates(tmp_path):
    report = pd.read_csv(load_release().directory / "test_predictions.csv")
    payload = open_dashboard(tmp_path / "forecast.sqlite3")
    assert len(payload["history"]) == len(report)
    for point, record in zip(
        payload["history"], report.to_dict("records"), strict=True
    ):
        assert point["as_of_date"] == record["as_of_date"]
        assert point["target_end"] == record["target_end"]
        for field in ("prediction_pct", "target_pct", "baseline_pct"):
            assert point[field] == pytest.approx(record[field])
    metrics = payload["metrics"]
    assert len(metrics) > 1
    assert metrics == sorted(metrics, key=lambda row: row["mae_pp"])
    assert len({row["rows"] for row in metrics}) == 1


def test_published_pending_forecast_survives_restart_and_reports_cached_source(
    tmp_path,
):
    database = tmp_path / "forecast.sqlite3"
    snapshot = open_dashboard(database)
    original_log = forecast_log(database)
    (record,) = snapshot["published"]
    latest = history(database)[-1]
    assert snapshot["data"]["status"] == "snapshot"
    assert snapshot["offline"] is True
    assert snapshot["forecast"]["as_of_date"] == latest.trade_date.isoformat()
    assert snapshot["forecast"]["prediction_pct"] == record["prediction_pct"]
    assert snapshot["forecast"]["baseline_pct"] == record["baseline_pct"]

    success = refresh_history(
        database,
        today=latest.trade_date,
        fetch=lambda start, end, *, ca_file: history(database)[-25:],
    )

    def unavailable(start, end, *, ca_file):
        raise OSError("test exchange unavailable")

    refresh_history(
        database, today=latest.trade_date + timedelta(days=1), fetch=unavailable
    )
    restarted = open_dashboard(database)
    assert_frame_equal(original_log, forecast_log(database))
    assert restarted["published"] == [record]
    assert record["completed"] == 0
    assert record["target_end"] is None and record["target_pct"] is None
    assert restarted["forecast"] == snapshot["forecast"]
    assert restarted["data"]["status"] == "cache"
    assert datetime.fromisoformat(restarted["data"]["updated_at"]) == (
        datetime.fromisoformat(success.updated_at)
    )
    assert "последнее проверенное закрытие" in restarted["problem"]


@pytest.mark.parametrize(
    ("published_at", "expected_status"),
    [
        ("2026-11-29T20:59:59+00:00", "on_time"),
        ("2026-11-29T21:00:00+00:00", "unknown"),
        ("2026-12-05T12:00:00+00:00", "late"),
    ],
)
def test_published_forecast_keeps_timing_when_fact_arrives(
    tmp_path, monkeypatch, published_at, expected_status
):
    database = tmp_path / "forecast.sqlite3"
    published_time = datetime.fromisoformat(published_at)

    class FrozenClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return published_time.astimezone(tz)

    monkeypatch.setattr(forecast, "datetime", FrozenClock)
    original = open_dashboard(database)["published"][0]
    assert original["as_of_date"] == "2026-11-27"
    assert original["evaluation_status"] == "pending"
    anchor = history(database)[-1]
    dates = ("2026-11-30", "2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04")
    additions = [
        anchor,
        *(replace(anchor, trade_date=date.fromisoformat(day)) for day in dates),
    ]
    refresh_history(
        database,
        today=additions[-1].trade_date,
        fetch=lambda *args, **kwargs: history(database)[-25:-1] + additions,
    )
    initial_record = open_dashboard(database)["published"][0]
    assert initial_record["evaluation_status"] == expected_status
    assert initial_record["target_start"] == dates[0]
    assert initial_record["target_end"] == dates[-1]
    assert initial_record["target_pct"] == 0
    for field in (
        "as_of_date",
        "model_version",
        "published_at_utc",
        "prediction_pct",
        "baseline_pct",
    ):
        assert initial_record[field] == original[field]
    assert datetime.fromisoformat(initial_record["published_at_utc"]) == published_time
    assert open_dashboard(database)["published"][0] == initial_record


def test_legacy_fact_without_anchor_history_stays_visible_as_unknown(tmp_path):
    database = tmp_path / "forecast.sqlite3"
    initialize(database)
    with store(database) as db, db:
        db.execute("ALTER TABLE forecasts DROP COLUMN target_start")
        db.execute(
            """INSERT INTO forecasts VALUES
                ('2000-01-03', 'legacy', 'ridge', '2000-01-03T19:00:00+00:00',
                 1.0, 0.9, NULL, 5, '2000-01-10', 1.1, 'snapshot')"""
        )
    record = open_dashboard(database)["published"][0]
    assert record["model_version"] == "legacy"
    assert record["target_pct"] == 1.1
    assert record["target_start"] is None
    assert record["evaluation_status"] == "unknown"
