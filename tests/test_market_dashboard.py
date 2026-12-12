from dataclasses import replace
from datetime import UTC, date, datetime

from fastapi.testclient import TestClient

import app
from imoex.service import forecast


def test_saturday_shows_last_main_close_and_next_five_sessions(tmp_path, monkeypatch):
    db = tmp_path / "weekend.db"
    forecast.initialize(db)
    rows = forecast.history(db)
    today = date(2026, 12, 12)
    dates = [
        date(2026, 11, 30),
        *(date(2026, 12, d) for d in (1, 2, 3, 4, 7, 8, 9, 10, 11)),
    ]
    tail = [
        replace(rows[-1], trade_date=day, close=2350 + i) for i, day in enumerate(dates)
    ]

    def update(db):
        return forecast.refresh_history(
            db, today=today, fetch=lambda *a, **kw: [*rows[-25:], *tail]
        )

    monkeypatch.setattr(app, "refresh_history", update)
    monkeypatch.setattr(
        app, "utc_now", lambda: datetime(2026, 12, 11, 22, 10, tzinfo=UTC)
    )
    with TestClient(app.create_app(db, offline=False)) as client:
        for response in (client.get("/api/dashboard"), client.post("/api/refresh")):
            assert response.status_code == 200
            data = response.json()
            assert data["forecast"]["as_of_date"] == "2026-12-11"
            market = data["market"]
            assert market["today"] == "2026-12-12"
            assert market["expected_date"] == "2026-12-11"
            assert market["freshness"] == "current"
            quote = market["quotes"][-1]
            assert quote["date"] == data["data"]["latest_date"] == "2026-12-11"
            assert quote["close"] == 2359 and quote["previous"] == 2358
            assert quote["sessions"] == [f"2026-12-{i}" for i in range(14, 19)]
            assert market["quotes"][-6]["sessions"][-1] == "2026-12-11"


def test_stale_success_does_not_move_forecast_into_current_week(tmp_path, monkeypatch):
    db = tmp_path / "lag.db"
    forecast.initialize(db)
    rows = forecast.history(db)
    persisted = rows[-1]
    dates = [date(2026, 11, 30), *(date(2026, 12, d) for d in (1, 2, 3, 4))]
    actual = [replace(persisted, trade_date=day) for day in dates]
    monkeypatch.setattr(app, "utc_now", lambda: datetime(2026, 12, 12, 11, tzinfo=UTC))
    monkeypatch.setattr(
        app,
        "refresh_history",
        lambda db: forecast.refresh_history(
            db, today=date(2026, 12, 12), fetch=lambda *a, **kw: [*rows[-25:], *actual]
        ),
    )
    with TestClient(app.create_app(db, offline=False)) as client:
        payload = client.get("/api/dashboard").json()
    assert payload["data"]["status"] == "iss"
    assert payload["market"]["freshness"] == "stale"
    assert payload["market"]["expected_date"] == "2026-12-11"
    assert payload["forecast"]["as_of_date"] == "2026-12-04"
    assert payload["market"]["quotes"][-1]["sessions"] == [
        f"2026-12-{d:02}" for d in range(7, 12)
    ]


def test_pending_today_and_outside_calendar():
    from imoex.market.iss import read_main_session_calendar
    from imoex.service.market import market_snapshot, next_sessions

    cal = read_main_session_calendar()
    assert next_sessions(date(2026, 12, 30), cal) == [
        date(2027, 1, d) for d in (4, 5, 6, 8, 11)
    ]
    assert next_sessions(date(2027, 12, 30), cal) == []
    rows = forecast.training_history()[0]
    market = market_snapshot(rows, date(2026, 11, 30), cal, date(2026, 11, 20))
    assert market.freshness == "awaiting_close"
    assert market.quotes[-1].sessions == [
        date(2026, 11, 30),
        *(date(2026, 12, d) for d in (1, 2, 3, 4)),
    ]
    assert market.quotes[0].change is not None
    assert market.quotes[-5].change is None
    assert (
        market_snapshot(rows, date(2028, 1, 1), cal, date(2026, 11, 20)).freshness
        == "unknown"
    )


def test_snapshot_to_today_experimental_is_separate_and_calendar_rolls(
    tmp_path, monkeypatch
):
    from imoex.direction import service as ds
    from imoex.volatility.release import active_version

    db = tmp_path / "current.db"
    forecast.initialize(db)
    rows = forecast.history(db)
    timeline = [
        date(2026, 11, 30),
        *(date(2026, 12, d) for d in (1, 2, 3, 4, 7, 8, 9, 10, 11, 14)),
    ]
    prices = [
        replace(rows[-1], trade_date=day, close=2350 + i)
        for i, day in enumerate(timeline)
    ]
    now = datetime(2026, 12, 12, 11, tzinfo=UTC)

    def update(db):
        stamp = now.astimezone(forecast.MOSCOW).date()
        return forecast.refresh_history(
            db,
            today=stamp,
            fetch=lambda start, end, **kw: [
                p for p in rows + prices if start <= p.trade_date <= end
            ],
        )

    monkeypatch.setattr(app, "refresh_history", update)
    monkeypatch.setattr(app, "utc_now", lambda: now)
    monkeypatch.setattr(app, "remaining_delay", lambda *a: None)
    root = ds.DEFAULT
    with TestClient(
        app.create_app(
            db,
            offline=False,
            demo_direction=root / active_version(root, pointer="candidate.json"),
        )
    ) as client:
        sat = client.get("/api/dashboard").json()
        assert (
            sat["direction"]["as_of_date"]
            == sat["forecast"]["as_of_date"]
            == "2026-12-11"
        )
        assert (
            sat["direction_status"] == "experimental"
            and sat["direction_published"] == []
        )
        now = datetime(2026, 12, 14, 18, tzinfo=UTC)
        monday = client.post("/api/refresh").json()
        assert monday["market"]["today"] == "2026-12-14"
        assert (
            monday["direction"]["as_of_date"]
            == monday["forecast"]["as_of_date"]
            == "2026-12-14"
        )
        assert monday["market"]["quotes"][-1]["sessions"] == [
            "2026-12-15",
            "2026-12-16",
            "2026-12-17",
            "2026-12-18",
            "2026-12-21",
        ]
        assert monday["direction_published"] == []
    assert ds.public_log(db) == []


def test_local_dashboard_requests_iss_in_its_own_database(tmp_path, monkeypatch):
    attempted = []
    monkeypatch.setattr(app, "ROOT", tmp_path)

    def exchange(db):
        attempted.append(db)
        return forecast.refresh_history(
            db,
            today=date(2026, 12, 12),
            fetch=lambda *a, **kw: forecast.history(db)[-25:],
        )

    monkeypatch.setattr(app, "refresh_history", exchange)
    with TestClient(app.create_live_demo()) as client:
        data = client.get("/api/dashboard").json()
    assert attempted == [tmp_path / "runtime/direction-work/live-demo.sqlite3"]
    assert not data["offline"]
    assert (
        data["direction_status"] == "experimental" and not data["direction_published"]
    )
    assert not (tmp_path / "runtime/forecast.sqlite3").exists()


def test_main_dashboard_shows_experiment_without_official_release(
    tmp_path, monkeypatch
):
    from imoex.direction import service as ds

    db = tmp_path / "current.db"
    forecast.initialize(db)
    monkeypatch.setattr(app, "refresh_history", lambda db: forecast.refresh_state(db))
    with TestClient(app.create_app(db, offline=False)) as client:
        for response in (client.get("/api/dashboard"), client.post("/api/refresh")):
            payload = response.json()
            assert payload["direction_status"] == "experimental"
            assert payload["direction_experimental"] is True
            assert (
                payload["direction"]["as_of_date"] == payload["forecast"]["as_of_date"]
            )
            assert payload["direction"]["thresholds"] == []
            assert len(payload["direction_history"]) == 479
            assert not payload["direction_published"]
    with forecast.store(db) as conn:
        assert (
            conn.execute("select count(*) from direction_forecasts").fetchone()[0] == 0
        )
    assert ds.public_log(db) == []


def test_experimental_history_keeps_its_label_after_a_missing_close(tmp_path):
    db = tmp_path / "gap.db"
    forecast.initialize(db)
    rows = forecast.history(db)
    # The next close after 27 November should be 30 November, not 1 December.
    day = date(2026, 12, 1)
    packet = [*rows[-25:], replace(rows[-1], trade_date=day)]
    forecast.refresh_history(db, today=day, fetch=lambda *a, **kw: packet)

    with TestClient(app.create_app(db, offline=True)) as client:
        payload = client.get("/api/dashboard").json()

    assert payload["direction_status"] == "insufficient_history"
    assert payload["direction"] is None
    assert len(payload["direction_history"]) == 479
    assert payload["direction_experimental"] is True
    assert payload["direction_published"] == []


def test_official_pointer_takes_priority_over_experiment(tmp_path, monkeypatch):
    from imoex.direction import service as ds
    from imoex.direction.train import dataset, fit

    # Simulate the independently verified active loader and an existing release pointer.
    monkeypatch.setattr(app, "DIRECTION_ARTIFACTS", tmp_path)
    (tmp_path / "active_model.json").write_text('{"model_version":"aaaaaaaaaaaaaaaa"}')
    model = fit(
        dataset(forecast.training_history()[0][:300]).dropna(),
        "short",
        dict(C=1),
        "binary",
    )
    official = ds.Bundle("a" * 16, model, [], set())
    monkeypatch.setattr(ds, "from_pointer", lambda root: official)
    db = tmp_path / "official.sqlite3"
    with TestClient(app.create_app(db, offline=True)) as client:
        data = client.get("/api/dashboard").json()
    assert data["direction_status"] == "ready"
    assert data["direction_experimental"] is False
    assert data["direction"]["model_version"] == official.version
    assert len(data["direction_published"]) == 1
