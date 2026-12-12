from dataclasses import replace
from datetime import date

import pandas as pd

from imoex.direction.service import public_log
from imoex.service import forecast


def test_daily_without_browser_and_missed_dates(tmp_path):
    db = tmp_path / "test.sqlite3"
    forecast.initialize(db)
    rows = forecast.history(db)[-25:]
    calls = []

    def fetch(start, end, **kw):
        calls.append(end)
        return [r for r in rows if start <= r.trade_date <= end]

    assert forecast.daily(db, date(2026, 11, 29), fetch=fetch)["status"] == "closed"
    first = date(2026, 11, 30)
    assert forecast.daily(db, first, fetch=fetch)["status"] == "waiting"
    assert forecast.forecast_log(db).empty
    for d in pd.bdate_range("2026-11-30", periods=5):
        rows.append(replace(rows[-1], trade_date=d.date()))
        assert forecast.daily(db, d.date(), fetch=fetch)["status"] == "ready"
    assert len(calls) == 6 and len(forecast.forecast_log(db)) == 5
    forecast.daily(db, d.date(), fetch=fetch)
    assert len(forecast.forecast_log(db)) == 5
    assert public_log(db) == []
    off = tmp_path / "other.sqlite3"
    forecast.initialize(off)
    report = forecast.daily(off, d.date(), fetch=fetch)
    assert len(report["missed"]) == 4
    assert len(forecast.forecast_log(off)) == 1


def test_busy_timer_never_calls_iss(tmp_path):
    db = tmp_path / "db"
    forecast.initialize(db)
    with forecast.refresh_guard(db):
        result = forecast.daily(db, date(2026, 11, 30), fetch=lambda *a, **k: 1 / 0)
    assert result["status"] == "busy"


def test_diagnostic_error_does_not_undo_ridge(tmp_path, monkeypatch):
    from imoex.direction import service as ds

    db = tmp_path / "db"
    forecast.initialize(db)
    monkeypatch.setattr(ds, "from_pointer", lambda *a: object())
    monkeypatch.setattr(ds, "observation_report", lambda *a: 1 / 0)
    monkeypatch.setattr(ds, "record", lambda *a: 1 / 0)
    report = forecast.daily(db, date(2026, 11, 27), shadow=True, offline=True)
    assert report["status"] == "partial"
    assert len(forecast.forecast_log(db)) == 1


def test_no_false_calendar_warning_on_lookback_and_warn_before_expiry(tmp_path, caplog):
    db = tmp_path / "calendar.db"
    forecast.initialize(db)
    rows = forecast.history(db)
    forecast.refresh_history(
        db, today=rows[-1].trade_date, fetch=lambda *a, **kw: rows[-25:]
    )
    assert "выходит за непрерывное покрытие" not in caplog.text
    forecast.refresh_history(
        db, today=date(2027, 12, 20), fetch=lambda *a, **kw: rows[-25:]
    )
    assert "истекает" in caplog.text
