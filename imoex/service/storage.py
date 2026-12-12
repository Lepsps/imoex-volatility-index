"""SQLite schema and shared quote access for both forecasts."""

import sqlite3
from contextlib import contextmanager
from dataclasses import asdict
from datetime import date
from pathlib import Path

from imoex.market.iss import DailyPrice

SCHEMA = """
CREATE TABLE IF NOT EXISTS daily_prices (
    trade_date TEXT PRIMARY KEY, board TEXT NOT NULL, session INTEGER NOT NULL,
    source TEXT NOT NULL, open REAL, high REAL, low REAL, close REAL NOT NULL,
    segment INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS refresh_state (
    id INTEGER PRIMARY KEY CHECK(id=1), attempted_at TEXT, updated_at TEXT,
    status TEXT NOT NULL, latest_date TEXT
);
CREATE TABLE IF NOT EXISTS snapshot_state (
    id INTEGER PRIMARY KEY CHECK(id=1), last_date TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS snapshot_schedule (id INTEGER PRIMARY KEY CHECK(id=1), complete INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS calendar_state (
    id INTEGER PRIMARY KEY CHECK(id=1), version TEXT NOT NULL,
    breaks TEXT NOT NULL, closed TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS direction_forecasts (
    as_of_date TEXT NOT NULL, model_version TEXT NOT NULL, recorded_at_utc TEXT NOT NULL,
    origin TEXT NOT NULL, published_at_utc TEXT, source TEXT NOT NULL,
    probabilities TEXT NOT NULL, expanding TEXT NOT NULL, last252 TEXT NOT NULL,
    signed_prediction INTEGER NOT NULL, rms_20 REAL NOT NULL, permitted TEXT NOT NULL,
    ordinal INTEGER NOT NULL, segment INTEGER NOT NULL, completed INTEGER NOT NULL DEFAULT 0,
    target_start TEXT, target_end TEXT, actual_return_pct REAL,
    PRIMARY KEY (as_of_date,model_version)
);
CREATE TABLE IF NOT EXISTS forecasts (
    as_of_date TEXT NOT NULL, model_version TEXT NOT NULL, method TEXT NOT NULL,
    published_at_utc TEXT NOT NULL, prediction_pct REAL NOT NULL, baseline_pct REAL NOT NULL,
    historical_percentile REAL, completed INTEGER NOT NULL DEFAULT 0,
    target_end TEXT, actual_pct REAL, source TEXT NOT NULL, target_start TEXT,
    PRIMARY KEY(as_of_date, model_version)
);
"""


@contextmanager
def store(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=10)
    try:
        connection.row_factory = sqlite3.Row
        connection.executescript(SCHEMA)
        yield connection
    finally:
        connection.close()


def price_rows(connection: sqlite3.Connection) -> list[DailyPrice]:
    records = connection.execute(
        "SELECT * FROM daily_prices ORDER BY trade_date"
    ).fetchall()
    return [
        DailyPrice(
            **(dict(row) | {"trade_date": date.fromisoformat(row["trade_date"])})
        )
        for row in records
    ]


def insert_prices(connection: sqlite3.Connection, rows: list[DailyPrice]) -> None:
    connection.executemany(
        """INSERT INTO daily_prices VALUES
          (:trade_date, :board, :session, :source, :open, :high, :low, :close, :segment)""",
        (asdict(row) | {"trade_date": row.trade_date.isoformat()} for row in rows),
    )


@contextmanager
def refresh_guard(database):
    """Coordinate ISS calls across API and timer without holding a SQL lock."""
    import fcntl

    with database.with_suffix(".refresh.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
        else:
            yield True
