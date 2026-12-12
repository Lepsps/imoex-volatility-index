import asyncio
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, timedelta
from threading import Event

import pytest
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient

from app import create_app
from imoex.market.iss import DailyPrice
from imoex.service import forecast


def test_dashboard_serves_existing_forecast_and_history(tmp_path):
    with TestClient(
        create_app(database=tmp_path / "test.sqlite3", offline=True)
    ) as client:
        assert client.get("/healthz").json() == {"status": "ok"}
        ready = client.get("/readyz")
        assert ready.status_code == 200 and ready.json() == {"status": "ready"}
        response = client.get("/api/dashboard")
        assert response.status_code == 200
        payload = response.json()
        assert payload["forecast"]["as_of_date"] == "2026-11-27"
        assert round(payload["forecast"]["prediction_pct"], 2) == 1.19
        assert payload["data"]["status"] == "snapshot"
        assert (
            len(payload["history"]) == forecast.load_release().metadata["test"]["rows"]
        )
        assert len(payload["published"]) == 1
        assert payload["published"][0]["target_pct"] is None
        assert payload["published"][0]["target_start"] is None
        assert payload["published"][0]["evaluation_status"] == "pending"
        home = client.get("/")
        assert home.status_code == 200
        assert 'lang="ru"' in home.text and "/assets/component.js" in home.text
        assert client.get("/assets/component.js").status_code == 200
        assert client.get("/assets/component.css").status_code == 200
        font = client.get("/assets/source-sans-3.woff2")
        assert font.content.startswith(b"wOF2")
        assert client.get("/assets/plotly.js").status_code == 200


def test_healthz_remains_live_when_startup_cannot_open_sqlite(tmp_path):
    database = tmp_path / "directory-in-place-of-sqlite"
    database.mkdir()
    with TestClient(create_app(database=database, offline=True)) as client:
        assert client.get("/healthz").json() == {"status": "ok"}
        response = client.get("/readyz")
        assert response.status_code == 503
        assert response.json() == {"status": "unavailable"}


@pytest.mark.parametrize(
    "alter",
    [
        "ALTER TABLE forecasts RENAME COLUMN as_of_date TO invalid_as_of_date",
        "ALTER TABLE refresh_state RENAME COLUMN id TO invalid_id",
        "ALTER TABLE snapshot_state RENAME COLUMN last_date TO invalid_last_date",
        "ALTER TABLE calendar_state RENAME COLUMN version TO invalid_version",
    ],
)
def test_readyz_rejects_sqlite_with_prices_and_invalid_schema(tmp_path, alter):
    database = tmp_path / "test.sqlite3"
    forecast.initialize(database)
    with forecast.store(database) as db, db:
        db.execute(alter)
    with TestClient(create_app(database=database, offline=True)) as client:
        assert client.get("/healthz").json() == {"status": "ok"}
        response = client.get("/readyz")
        assert response.status_code == 503
        assert response.json() == {"status": "unavailable"}


@pytest.mark.parametrize("finish_while_reading_cached_snapshot", [False, True])
def test_slow_iss_refresh_serves_parallel_dashboard_and_manual_request(
    tmp_path, monkeypatch, finish_while_reading_cached_snapshot
):
    database = tmp_path / "test.sqlite3"
    forecast.initialize(database)
    tail = forecast.history(database)[-25:]
    anchor = tail[-1]
    latest = DailyPrice(
        date(2026, 11, 30), "SNDX", 1, "iss_main", 2365, 2370, 2360, 2365
    )
    started, reply = Event(), Event()
    requests = []

    def fetch(start, end, *, ca_file):
        requests.append((start, end))
        started.set()
        assert reply.wait(timeout=10)
        return [row for row in (*tail, latest) if start <= row.trade_date <= end]

    def update(db):
        return forecast.refresh_history(db, today=latest.trade_date, fetch=fetch)

    def snapshot(db, release, **options):
        stored = forecast.dashboard_snapshot(db, release, **options)
        if finish_while_reading_cached_snapshot and stored[0].status == "snapshot":
            reply.set()
            first.result(timeout=5)
        return stored

    monkeypatch.setattr("app.refresh_history", update)
    monkeypatch.setattr("app.dashboard_snapshot", snapshot)
    api = create_app(database=database, offline=False)

    def request(method, path):
        async def send():
            async with AsyncClient(
                transport=ASGITransport(app=api), base_url="http://test"
            ) as client:
                return await client.request(method, path)

        return asyncio.run(send())

    with ThreadPoolExecutor(max_workers=3) as pool:
        first = pool.submit(request, "POST", "/api/refresh")
        try:
            assert started.wait(timeout=5)
            cached_requests = [pool.submit(request, "GET", "/api/dashboard")]
            if not finish_while_reading_cached_snapshot:
                cached_requests.append(pool.submit(request, "POST", "/api/refresh"))
            for pending in cached_requests:
                result = pending.result(timeout=3)
                assert result.status_code == 200
                stored = result.json()
                assert stored["refresh_in_progress"] is True
                assert stored["data"]["latest_date"] == anchor.trade_date.isoformat()
                assert stored["forecast"]["as_of_date"] == anchor.trade_date.isoformat()
            assert first.done() == finish_while_reading_cached_snapshot
        finally:
            reply.set()
        refreshed = first.result(timeout=5)

    assert refreshed.status_code == 200
    assert refreshed.json()["refresh_in_progress"] is False
    assert refreshed.json()["data"]["latest_date"] == latest.trade_date.isoformat()
    assert requests == [(tail[0].trade_date, latest.trade_date)]


def test_published_dashboard_can_read_while_sqlite_has_uncommitted_update(tmp_path):
    database = tmp_path / "test.sqlite3"
    forecast.initialize(database)
    release = forecast.load_release()
    saved = forecast.current_forecast(database, release)
    with ThreadPoolExecutor(max_workers=1) as pool, forecast.store(database) as db:
        db.execute("BEGIN IMMEDIATE")
        db.execute(
            "INSERT INTO refresh_state VALUES (1, NULL, NULL, 'iss', '2026-11-30')"
        )
        pending = pool.submit(forecast.dashboard_snapshot, database, release)
        try:
            state, prediction, journal, problem = pending.result(timeout=3)
            assert state.latest_date == saved.as_of_date.isoformat()
            assert prediction == saved and problem is None
            assert journal.iloc[-1]["as_of_date"] == state.latest_date
        finally:
            db.rollback()


def test_manual_refresh_waits_fifteen_seconds_from_completed_attempt(
    tmp_path, monkeypatch
):
    database = tmp_path / "test.sqlite3"
    now = datetime(2026, 11, 30, 18, tzinfo=UTC)
    calls = []

    def update(db):
        nonlocal now
        calls.append(now)
        now += timedelta(seconds=2)
        with forecast.store(db) as connection, connection:
            connection.execute(
                """INSERT OR REPLACE INTO refresh_state VALUES
                (1, ?, ?, 'iss', (SELECT MAX(trade_date) FROM daily_prices))""",
                (now.isoformat(), now.isoformat()),
            )
        return forecast.refresh_state(db)

    monkeypatch.setattr("app.utc_now", lambda: now, raising=False)
    monkeypatch.setattr("app.refresh_history", update)
    with TestClient(create_app(database=database, offline=False)) as client:
        first = client.post("/api/refresh")
        now += timedelta(seconds=14)
        repeated = client.post("/api/refresh")
        assert len(calls) == 1
        assert first.status_code == repeated.status_code == 200
        assert repeated.json()["refresh_retry_after_seconds"] == 1
        assert repeated.json()["refresh_in_progress"] is False
        assert (
            repeated.json()["data"]["updated_at"] == first.json()["data"]["updated_at"]
        )
        now += timedelta(seconds=1)
        assert client.post("/api/refresh").status_code == 200
        assert len(calls) == 2


def test_automatic_interval_and_timeout_keep_verified_data(tmp_path, monkeypatch):
    database = tmp_path / "test.sqlite3"
    now = datetime(2026, 11, 30, 18, tzinfo=UTC)
    calls = []
    timed_out = False
    forecast.initialize(database)
    close = forecast.history(database)[-1]

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return now.astimezone(tz)

    def fetch(start, end, *, ca_file):
        calls.append(now)
        if timed_out:
            raise TimeoutError("simulated ISS timeout")
        return forecast.history(database)[-25:]

    def update(db):
        return forecast.refresh_history(db, today=close.trade_date, fetch=fetch)

    monkeypatch.setattr("app.refresh_history", update)
    monkeypatch.setattr("app.utc_now", lambda: now)
    monkeypatch.setattr(forecast, "datetime", Clock)
    with TestClient(create_app(database=database, offline=False)) as client:
        response = client.get("/api/dashboard")
        assert response.status_code == 200
        verified = response.json()
        assert verified["data"]["status"] == "iss"
        now += timedelta(minutes=5) - timedelta(microseconds=1)
        assert client.get("/api/dashboard").json()["data"] == verified["data"]
        assert len(calls) == 1

        timed_out = True
        now += timedelta(microseconds=1)
        response = client.get("/api/dashboard")
        assert response.status_code == 200
        cached = response.json()
        assert cached["data"]["status"] == "cache"
        assert cached["forecast"] == verified["forecast"]
        assert cached["data"]["updated_at"] == verified["data"]["updated_at"]
        assert cached["refresh_retry_after_seconds"] == 15
        assert not cached["refresh_in_progress"]
        assert len(calls) == 2

        now += timedelta(seconds=15) - timedelta(microseconds=1)
        assert client.post("/api/refresh").json()["refresh_retry_after_seconds"] == 1
        assert len(calls) == 2
        now += timedelta(microseconds=1)
        timed_out = False
        assert client.post("/api/refresh").json()["data"]["status"] == "iss"
        assert len(calls) == 3


def test_unexpected_error_releases_update_lock_and_offline_does_not_use_iss(
    tmp_path, monkeypatch
):
    database = tmp_path / "test.sqlite3"
    attempts = []

    def update(db):
        attempts.append(db)
        if len(attempts) == 1:
            raise RuntimeError("simulated unexpected failure")
        return forecast.refresh_state(db)

    monkeypatch.setattr("app.refresh_history", update)
    with TestClient(create_app(database=database, offline=False)) as client:
        with pytest.raises(RuntimeError, match="simulated unexpected failure"):
            client.post("/api/refresh")
        retry = client.post("/api/refresh")
        assert retry.status_code == 200
        assert retry.json()["refresh_in_progress"] is False
    with TestClient(create_app(database=database, offline=True)) as client:
        offline = client.get("/api/dashboard").json()
        assert offline["offline"] is True
        assert offline["refresh_in_progress"] is False
        assert offline["refresh_retry_after_seconds"] is None
        assert client.post("/api/refresh").status_code == 409
    assert attempts == [database, database]
