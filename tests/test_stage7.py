import asyncio
import io
import json
import shutil
import socket
import ssl
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from urllib.error import URLError
from urllib.parse import parse_qs, urlsplit

import pytest
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient

import app
from app import create_app
from imoex.market import iss as moex_data
from imoex.market.download import save_snapshot
from imoex.market.iss import iss_reader
from imoex.ml.features import training_history
from imoex.service import forecast
from imoex.volatility.train import REPORT_NAMES

TESTS = Path(__file__).resolve().parent


def test_compose_uses_the_service_readiness_check():
    configuration = (TESTS.parent / "compose.yaml").read_text(encoding="utf-8")
    assert "http://127.0.0.1:8501/readyz" in configuration
    assert "condition: service_healthy" in configuration


@pytest.mark.parametrize("kind", ["missing", "corrupt", "empty", "directory"])
def test_readyz_rejects_bad_database_without_creating_or_touching_it(tmp_path, kind):
    database = tmp_path / "test.sqlite3"
    if kind == "corrupt":
        database.write_bytes(b"not-a-sqlite-file")
    elif kind == "empty":
        with forecast.store(database):
            pass
    elif kind == "directory":
        database.mkdir()
    before = database.read_bytes() if database.is_file() else None
    service = create_app(database=database, offline=True)

    async def probe():
        async with AsyncClient(
            transport=ASGITransport(app=service), base_url="http://test"
        ) as client:
            return await client.get("/readyz")

    response = asyncio.run(probe())
    assert response.status_code == 503
    assert response.json() == {"status": "unavailable"}
    if before is not None:
        assert database.read_bytes() == before
    elif kind == "missing":
        assert not database.exists()
    else:
        assert database.is_dir() and not list(database.iterdir())
    assert set(tmp_path.iterdir()) == ({database} if kind != "missing" else set())


@pytest.mark.parametrize("damage", ["missing", "corrupt", "invalid_value", "infinite"])
def test_readyz_checks_report_again_after_startup(tmp_path, monkeypatch, damage):
    active = forecast.load_release(version="4159fe2601c8961f")
    artifacts = tmp_path / "artifacts"
    release = artifacts / active.version
    release.mkdir(parents=True)
    for name in ("model.joblib", "metadata.json", *REPORT_NAMES):
        shutil.copyfile(active.directory / name, release / name)
    monkeypatch.setattr(
        app, "load_release", lambda version: forecast.load_release(artifacts, version)
    )
    monkeypatch.setattr(app, "active_version", lambda: active.version)
    app.report.cache_clear()
    try:
        with TestClient(
            create_app(database=tmp_path / "test.sqlite3", offline=True)
        ) as client:
            assert client.get("/readyz").json() == {"status": "ready"}
            report = release / "test_predictions.csv"
            if damage == "missing":
                report.unlink()
            elif damage == "corrupt":
                report.write_text("invalid report", encoding="utf-8")
            else:
                header = "as_of_date,target_end,prediction_pct,target_pct,baseline_pct"
                value = "inf" if damage == "infinite" else "unreadable"
                report.write_text(
                    f"{header}\n2025-01-03,2025-01-10,{value},1.0,1.0\n",
                    encoding="utf-8",
                )
            response = client.get("/readyz")
            assert response.status_code == 503
            assert response.json() == {"status": "unavailable"}
    finally:
        app.report.cache_clear()


def test_dashboard_from_recorded_iss_http_to_fresh_history_and_dns_fallback(
    tmp_path, monkeypatch
):
    rows, _ = training_history()
    anchor, latest = rows[-2:]
    snapshot = tmp_path / "history.csv"
    database = tmp_path / "forecast.sqlite3"
    save_snapshot(snapshot, rows[:-1], {"expected_calendar_supplied": True})
    forecast.initialize(database, snapshot)
    monkeypatch.setattr(forecast, "moscow_today", lambda: date(2026, 11, 29))

    recorded = json.loads(
        (TESTS / "fixtures" / "IMOEX-2026-11-27.json").read_text(encoding="utf-8")
    )["history"]
    (latest_row,) = recorded["data"]
    anchor_row = dict(zip(recorded["columns"], latest_row, strict=True))
    anchor_row.update(
        TRADEDATE=str(anchor.trade_date),
        TRADE_SESSION_DATE=str(anchor.trade_date),
        OPEN=anchor.open,
        HIGH=anchor.high,
        LOW=anchor.low,
        CLOSE=anchor.close,
    )

    def historical_price(price):
        fields = dict(
            anchor_row,
            TRADEDATE=str(price.trade_date),
            TRADE_SESSION_DATE=str(price.trade_date),
            OPEN=price.open,
            HIGH=price.high,
            LOW=price.low,
            CLOSE=price.close,
        )
        return [fields[key] for key in recorded["columns"]]

    pages = [[historical_price(p) for p in rows[-26:-1]], [latest_row]]
    requests = []
    dns_unavailable = False
    elapsed = timedelta()

    def clock():
        attempted_at = forecast.refresh_state(database).attempted_at
        return (
            datetime.fromisoformat(attempted_at) + elapsed
            if attempted_at
            else datetime.now(UTC)
        )

    monkeypatch.setattr("app.utc_now", clock)

    def recorded_urlopen(url, *, context, timeout):
        endpoint = urlsplit(url)
        assert endpoint.scheme == "https" and endpoint.netloc == "iss.moex.com"
        assert endpoint.path.endswith("/sessions/1/securities/IMOEX.json")
        assert context.check_hostname and context.verify_mode == ssl.CERT_REQUIRED
        query = parse_qs(endpoint.query)
        assert query["till"] == ["2026-11-29"]
        assert query["iss.only"] == ["history,history.cursor"]
        start = int(query["start"][0])
        requests.append((query["from"][0], start))
        if dns_unavailable:
            raise URLError(socket.gaierror(socket.EAI_AGAIN, "test DNS failure"))
        response = {
            "history": {"columns": recorded["columns"], "data": pages[start // 25]},
            "history.cursor": {
                "columns": ["INDEX", "TOTAL", "PAGESIZE"],
                "data": [[start, 26, 25]],
            },
        }
        return io.BytesIO(json.dumps(response).encode("utf-8"))

    monkeypatch.setattr(moex_data, "iss_reader", lambda _ca_file: iss_reader(None))
    monkeypatch.setattr(moex_data, "urlopen", recorded_urlopen)
    with TestClient(create_app(database=database, offline=False)) as client:
        response = client.get("/api/dashboard")
        response.raise_for_status()
        fresh = response.json()
        assert requests == [
            (str(rows[-26].trade_date), 0),
            (str(rows[-26].trade_date), 25),
        ]
        assert forecast.history(database)[-2:] == [anchor, latest]
        assert fresh["data"]["status"] == "iss"
        assert fresh["forecast"]["as_of_date"] == "2026-11-27"
        assert round(fresh["forecast"]["prediction_pct"], 2) == 1.19
        assert round(fresh["forecast"]["baseline_pct"], 2) == 1.33
        assert fresh["data"]["updated_at"] and fresh["problem"] is None
        success = forecast.refresh_state(database)
        by_date = {row["as_of_date"]: row for row in fresh["history"]}
        for selected, prediction, fact, end in (
            ("2026-04-09", 0.74, 0.29, "2026-04-16"),
            ("2026-07-15", 1.64, 3.33, "2026-07-22"),
        ):
            row = by_date[selected]
            assert row["prediction_pct"] == pytest.approx(prediction, abs=0.005)
            assert row["target_pct"] == pytest.approx(fact, abs=0.005)
            assert row["target_end"] == end
        assert client.get("/api/dashboard").json() == fresh
        assert len(requests) == 2

        dns_unavailable = True
        elapsed = timedelta(seconds=15)
        response = client.post("/api/refresh")
        response.raise_for_status()
        cached = response.json()
        assert requests[2:] == [(str(rows[-25].trade_date), 0)] * 2
        assert cached["data"]["status"] == "cache"
        assert "последнее проверенное закрытие" in cached["problem"]
        assert cached["forecast"] == fresh["forecast"]
        assert cached["data"]["updated_at"] == fresh["data"]["updated_at"]
        assert forecast.refresh_state(database).updated_at == success.updated_at
        assert forecast.history(database) == rows
        assert len(forecast.forecast_log(database)) == 1
        assert client.get("/readyz").json() == {"status": "ready"}
        assert len(requests) == 4
