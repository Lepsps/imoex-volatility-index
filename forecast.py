"""Check official closes, compute live forecasts and preserve their outcomes."""

import argparse
import hashlib
import json
import logging
import re
import sqlite3
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from datetime import UTC, date, datetime, timedelta
from itertools import pairwise
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
import sklearn

from download_history import read_snapshot
from features import (
    DEFAULT_SNAPSHOT,
    HORIZON,
    build_features,
    build_targets,
    resegment_history,
    snapshot_breaks,
    training_history,
)
from moex_data import (
    DEFAULT_CA_FILE,
    DEFAULT_CALENDAR,
    DailyPrice,
    HistoryError,
    calendar_coverage,
    fetch_history,
    normalize_history,
    read_main_session_calendar,
    validate_daily_range,
)
from train import (
    DEFAULT_ARTIFACTS,
    RELEASE_FORMAT,
    REPORT_NAMES,
    predict_nonnegative,
    release_id,
)

ROOT = Path(__file__).resolve().parent
DEFAULT_DATABASE = ROOT / "runtime" / "forecast.sqlite3"
MOSCOW = ZoneInfo("Europe/Moscow")
LOG = logging.getLogger(__name__)
PRICE_FIELDS = ("open", "high", "low", "close")
PublicationStatus = Literal["pending", "on_time", "late", "unknown"]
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
CREATE TABLE IF NOT EXISTS calendar_state (
    id INTEGER PRIMARY KEY CHECK(id=1), version TEXT NOT NULL,
    breaks TEXT NOT NULL, closed TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS forecasts (
    as_of_date TEXT NOT NULL, model_version TEXT NOT NULL, method TEXT NOT NULL,
    published_at_utc TEXT NOT NULL, prediction_pct REAL NOT NULL, baseline_pct REAL NOT NULL,
    historical_percentile REAL, completed INTEGER NOT NULL DEFAULT 0,
    target_end TEXT, actual_pct REAL, source TEXT NOT NULL, target_start TEXT,
    PRIMARY KEY(as_of_date, model_version)
);
"""


@dataclass(frozen=True)
class Release:
    directory: Path
    metadata: dict
    model: object

    @property
    def version(self) -> str:
        return self.metadata["model_version"]


@dataclass(frozen=True)
class Forecast:
    as_of_date: date
    model_version: str
    method: str
    prediction_pct: float
    baseline_pct: float
    historical_percentile: float | None


@dataclass(frozen=True)
class Refresh:
    status: str
    latest_date: str | None
    updated_at: str | None
    attempted_at: str | None
    added: int = 0


def moscow_today() -> date:
    return datetime.now(MOSCOW).date()


def publication_status(
    published_at_utc: datetime, target_start: date | None, *, completed: bool
) -> PublicationStatus:
    """Classify a completed window using Moscow dates when close times are unknown."""
    if not completed:
        return "pending"
    if target_start is None:
        return "unknown"
    if published_at_utc.tzinfo is None:
        published_at_utc = published_at_utc.replace(tzinfo=UTC)
    published_date = published_at_utc.astimezone(MOSCOW).date()
    if published_date < target_start:
        return "on_time"
    if published_date > target_start:
        return "late"
    return "unknown"


def active_version(artifacts: Path = DEFAULT_ARTIFACTS) -> str:
    version = json.loads((artifacts / "active_model.json").read_text(encoding="utf-8"))[
        "model_version"
    ]
    if not isinstance(version, str) or re.fullmatch(r"[0-9a-f]{16}", version) is None:
        raise ValueError("Некорректный идентификатор модели")
    return version


def verify_release_reports(directory: Path, metadata: dict) -> None:
    if "format_version" not in metadata:
        return
    report_hashes = metadata.get("report_sha256")
    if (
        metadata["format_version"] != RELEASE_FORMAT
        or not isinstance(report_hashes, dict)
        or set(report_hashes) != set(REPORT_NAMES)
        or any(
            report_hashes[name]
            != hashlib.sha256((directory / name).read_bytes()).hexdigest()
            for name in REPORT_NAMES
        )
    ):
        raise ValueError("Отчёты модели несовместимы или повреждены")


def load_release(
    artifacts: Path = DEFAULT_ARTIFACTS, version: str | None = None
) -> Release:
    version = active_version(artifacts) if version is None else version
    if re.fullmatch(r"[0-9a-f]{16}", version) is None:
        raise ValueError("Некорректный идентификатор модели")
    directory = artifacts / version
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    model_path = directory / "model.joblib"
    if (
        metadata["model_version"] != version
        or release_id(metadata) != version
        or metadata["horizon"] != HORIZON
        or metadata["unit"] != "percent_per_session"
        or metadata["versions"]["sklearn"] != sklearn.__version__
        or metadata["versions"]["numpy"] != np.__version__
        or metadata["versions"]["pandas"] != pd.__version__
        or metadata["versions"]["joblib"] != joblib.__version__
        or metadata["model_sha256"]
        != hashlib.sha256(model_path.read_bytes()).hexdigest()
    ):
        raise ValueError("Артефакт модели несовместим или повреждён")
    verify_release_reports(directory, metadata)
    model = joblib.load(model_path)
    if list(model.feature_names_in_) != metadata["features"]:
        raise ValueError("Схема признаков модели отличается от метаданных")
    return Release(directory, metadata, model)


def predict_latest(rows: list[DailyPrice], release: Release) -> Forecast:
    if len(rows) < 23:
        raise ValueError("Для оценки нужны 23 последовательных закрытия")
    current = build_features(rows).tail(1)
    columns = release.metadata["features"]
    missing = current[columns].isna().iloc[0]
    if missing.any():
        raise ValueError(
            "Не хватает непрерывной истории или полей для "
            + ", ".join(missing[missing].index)
        )
    prediction = float(predict_nonnegative(release.model, current, columns).iloc[0])
    completed = build_targets(rows)["target_pct"].dropna()
    percentile = (
        float(100 * (completed < prediction).mean()) if not completed.empty else None
    )
    return Forecast(
        rows[-1].trade_date,
        release.version,
        release.metadata["method"],
        prediction,
        float(current["rms_5"].iloc[0]),
        percentile,
    )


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


def _closed_in_saved_segments(rows: list[DailyPrice]) -> set[date]:
    return {
        a.trade_date + timedelta(days=offset)
        for a, b in pairwise(rows)
        if a.segment == b.segment
        for offset in range(1, (b.trade_date - a.trade_date).days)
    }


def _historical_calendar(
    rows: list[DailyPrice], snapshot: Path, snapshot_end: date
) -> tuple[set[date], set[date]]:
    prefix = [row for row in rows if row.trade_date <= snapshot_end]
    try:
        source, metadata = read_snapshot(snapshot)
        known_provenance = metadata.get("expected_calendar_supplied") or isinstance(
            metadata.get("manual_breaks"), list
        )
        if known_provenance and [replace(row, segment=0) for row in prefix] == [
            replace(row, segment=0) for row in source
        ]:
            closed = (
                _closed_in_saved_segments(source)
                if metadata.get("expected_calendar_supplied")
                else set()
            )
            return snapshot_breaks(source, metadata), closed
    except (OSError, ValueError):
        pass
    LOG.warning("Исходный снимок не подтверждён. Сохранены исторические границы ряда")
    breaks = {b.trade_date for a, b in pairwise(prefix) if b.segment != a.segment}
    return breaks, set()


def _calendar_version(calendar: Mapping[date, bool]) -> str:
    return hashlib.sha256(
        json.dumps(
            [(day.isoformat(), flag) for day, flag in sorted(calendar.items())]
        ).encode()
    ).hexdigest()


def _sync_calendar(
    db: sqlite3.Connection,
    rows: list[DailyPrice],
    calendar: Mapping[date, bool],
    snapshot: Path = DEFAULT_SNAPSHOT,
    initial_calendar: tuple[set[date], set[date]] | None = None,
    *,
    backfill: bool = False,
) -> tuple[list[DailyPrice], set[date], str]:
    version = _calendar_version(calendar)
    state = db.execute(
        "SELECT version, breaks, closed FROM calendar_state WHERE id=1"
    ).fetchone()
    if state is not None:
        breaks = {date.fromisoformat(day) for day in json.loads(state["breaks"])}
        closed = {date.fromisoformat(day) for day in json.loads(state["closed"])}
        if state["version"] == version:
            if backfill:
                update_facts(db, rows)
            return rows, breaks, version
    elif initial_calendar is not None:
        breaks, closed = initial_calendar
    else:
        origin = db.execute(
            "SELECT last_date FROM snapshot_state WHERE id=1"
        ).fetchone()
        cutoff = (
            date.fromisoformat(origin["last_date"]) if origin else rows[-1].trade_date
        )
        breaks, closed = _historical_calendar(rows, snapshot, cutoff)
    revised = resegment_history(
        rows, dict(calendar) | dict.fromkeys(closed, False), breaks
    )
    db.executemany(
        "UPDATE daily_prices SET segment=? WHERE trade_date=?",
        [
            (after.segment, after.trade_date.isoformat())
            for before, after in zip(rows, revised, strict=True)
            if before.segment != after.segment
        ],
    )
    changed_boundaries = {
        new.trade_date
        for (prev_old, old), (prev_new, new) in zip(
            pairwise(rows), pairwise(revised), strict=True
        )
        if (prev_old.segment != old.segment) != (prev_new.segment != new.segment)
    }
    update_facts(db, revised, _affected_forecasts(revised, changed_boundaries))
    db.execute(
        "INSERT OR REPLACE INTO calendar_state VALUES (1, ?, ?, ?)",
        (
            version,
            json.dumps(sorted(day.isoformat() for day in breaks)),
            json.dumps(sorted(day.isoformat() for day in closed)),
        ),
    )
    return revised, breaks, version


def initialize(
    database: Path,
    snapshot: Path = DEFAULT_SNAPSHOT,
    *,
    calendar_path: Path = DEFAULT_CALENDAR,
) -> None:
    with store(database) as db, db:
        db.execute("BEGIN IMMEDIATE")
        calendar = read_main_session_calendar(calendar_path)
        rows = price_rows(db)
        initial_calendar = None
        if not rows:
            rows, metadata = training_history(snapshot, calendar=calendar)
            if not rows:
                raise ValueError("Стартовый снимок закрытий пуст")
            insert_prices(db, rows)
            closed = (
                _closed_in_saved_segments(rows)
                if metadata.get("expected_calendar_supplied")
                else set()
            )
            initial_calendar = snapshot_breaks(rows, metadata), closed
        db.execute(
            "INSERT OR IGNORE INTO snapshot_state VALUES (1, ?)",
            (str(rows[-1].trade_date),),
        )
        _sync_calendar(db, rows, calendar, snapshot, initial_calendar, backfill=True)


def history(database: Path) -> list[DailyPrice]:
    with store(database) as db:
        return price_rows(db)


def _refresh_state(db: sqlite3.Connection) -> Refresh:
    status = db.execute(
        "SELECT status, latest_date, updated_at, attempted_at FROM refresh_state WHERE id=1"
    ).fetchone()
    if status is not None:
        return Refresh(**dict(status))
    last = db.execute("SELECT max(trade_date) FROM daily_prices").fetchone()[0]
    return Refresh("snapshot", last, None, None)


def refresh_state(database: Path) -> Refresh:
    with store(database) as db, db:
        db.execute("BEGIN")
        return _refresh_state(db)


def _affected_forecasts(rows: list[DailyPrice], changed: set[date]) -> set[str]:
    affected = set()
    if changed:
        for idx, row in enumerate(rows):
            if row.trade_date in changed:
                affected.update(
                    str(item.trade_date)
                    for item in rows[max(0, idx - HORIZON) : idx + 1]
                )
    return affected


def update_facts(
    db: sqlite3.Connection,
    rows: list[DailyPrice],
    affected: set[str] | None = None,
) -> None:
    columns = {record["name"] for record in db.execute("PRAGMA table_info(forecasts)")}
    if "target_start" not in columns:
        db.execute("ALTER TABLE forecasts ADD COLUMN target_start TEXT")
    pending = {
        record["as_of_date"]
        for record in db.execute(
            "SELECT DISTINCT as_of_date FROM forecasts WHERE target_end IS NULL"
        )
    }
    reevaluate = set(affected or ())
    dates = {str(row.trade_date): idx for idx, row in enumerate(rows)}
    if rows:
        for record in db.execute(
            """SELECT DISTINCT as_of_date, target_end FROM forecasts
                WHERE target_start IS NULL AND target_end IS NOT NULL"""
        ):
            session = record["as_of_date"]
            idx = dates.get(session)
            if idx is None:
                continue
            old_end = date.fromisoformat(record["target_end"])
            future = rows[idx + 1 : idx + 1 + HORIZON]
            gap = any(
                row.trade_date <= old_end and row.segment != rows[idx].segment
                for row in future
            )
            if gap or len(future) == HORIZON or rows[-1].trade_date >= old_end:
                reevaluate.add(session)
    if not pending and not reevaluate:
        return
    facts = build_targets(rows)
    for session in pending | reevaluate:
        idx = dates.get(session)
        if idx is None:
            continue
        future = rows[idx + 1 : idx + 1 + HORIZON]
        count = sum(row.segment == rows[idx].segment for row in future)
        fact = facts.iloc[idx]
        target_end = (
            None if pd.isna(fact["target_end"]) else str(fact["target_end"].date())
        )
        target_value = (
            None if pd.isna(fact["target_pct"]) else float(fact["target_pct"])
        )
        target_start = (
            future[0].trade_date.isoformat() if target_end is not None else None
        )
        db.execute(
            "UPDATE forecasts SET completed=?, target_start=?, target_end=?, actual_pct=? "
            "WHERE as_of_date=? AND (target_end IS NULL OR ?)",
            (
                count,
                target_start,
                target_end,
                target_value,
                session,
                session in reevaluate,
            ),
        )


def _verified_packet(
    rows: list[DailyPrice], start: date, day: date
) -> list[DailyPrice]:
    if any(not start <= row.trade_date <= day for row in rows):
        raise HistoryError("ISS вернул закрытие вне запрошенного периода")
    if not any(row.trade_date == start for row in rows):
        raise HistoryError("В ответе ISS нет начального закрытия запрошенного периода")
    for row in rows:
        validate_daily_range(row)
    return normalize_history(rows, expected_sessions=())


class _ConcurrentRevision(HistoryError):
    """A competing update changed a quote while the response was in flight."""


def _merge_iss_price(
    existing: DailyPrice, reported: DailyPrice, observed: DailyPrice | None
) -> DailyPrice:
    different_identity = (existing.board, existing.session, existing.source) != (
        reported.board,
        reported.session,
        reported.source,
    )
    prices = {
        key: value
        for key in PRICE_FIELDS
        if (value := getattr(reported, key)) is not None
    }
    merged = replace(existing, **prices)
    if different_identity or merged != existing:
        if replace(existing, segment=0) != observed:
            raise _ConcurrentRevision(
                f"{reported.trade_date}: котировка изменена другим обновлением"
            )
        if different_identity:
            raise HistoryError(
                f"{reported.trade_date}: ISS изменил площадку, сессию или источник"
            )
    validate_daily_range(merged)
    return merged


def _refresh_once(
    database: Path,
    day: date,
    ca_file: Path,
    fetch,
    calendar_path: Path,
    *,
    retry: bool = False,
) -> Refresh:
    with store(database) as db, db:
        db.execute("BEGIN")
        calendar = read_main_session_calendar(calendar_path)
        state = db.execute("SELECT version FROM calendar_state WHERE id=1").fetchone()
        if state is None or state["version"] != _calendar_version(calendar):
            db.rollback()
            db.execute("BEGIN IMMEDIATE")
            calendar = read_main_session_calendar(calendar_path)
        before = price_rows(db)
        if before:
            before, breaks, calendar_version = _sync_calendar(db, before, calendar)
        snapshot = db.execute(
            "SELECT last_date FROM snapshot_state WHERE id=1"
        ).fetchone()
    if not before:
        raise ValueError("Сначала загрузите стартовый снимок")
    start = before[-1].trade_date
    snapshot_end = date.fromisoformat(snapshot["last_date"]) if snapshot else start
    for previous, row in pairwise(before):
        if row.trade_date > snapshot_end and previous.segment != row.segment:
            # Retry from before the earliest unresolved gap in the live tail.
            start = previous.trade_date
            break
    if retry:
        day = max(day, before[-1].trade_date)
    if day < before[-1].trade_date:
        raise ValueError(
            "Дата обновления предшествует последнему сохранённому закрытию"
        )
    first_covered, last_covered = calendar_coverage(calendar)
    if start < first_covered or day > last_covered:
        LOG.warning(
            "Период обновления %s — %s выходит за непрерывное покрытие календаря %s — %s. "
            "Для неизвестных дней применяются консервативные правила",
            start,
            day,
            first_covered,
            last_covered,
        )

    observed = {row.trade_date: replace(row, segment=0) for row in before}
    packet = _verified_packet(fetch(start, day, ca_file=ca_file), start, day)
    with store(database) as db, db:
        db.execute("BEGIN IMMEDIATE")
        latest = db.execute("SELECT version FROM calendar_state WHERE id=1").fetchone()
        if (
            latest["version"] != calendar_version
            or read_main_session_calendar(calendar_path) != calendar
        ):
            raise HistoryError("Календарь изменился во время выгрузки ISS")
        kept = price_rows(db)
        by_date = {row.trade_date: row for row in kept}
        revised = {}
        for reported in packet:
            existing = by_date.get(reported.trade_date)
            if existing is None:
                continue
            corrected = _merge_iss_price(
                existing, reported, observed.get(reported.trade_date)
            )
            if corrected != existing:
                revised[reported.trade_date] = corrected
        anchor = by_date[start]
        new = [row for row in packet if row.trade_date not in by_date]
        existing_tail = [row for row in kept if row.trade_date >= start]
        tail = normalize_history(
            (
                replace(revised.get(row.trade_date, row), segment=0)
                for row in (*existing_tail, *new)
            ),
            calendar=calendar,
            breaks=breaks,
        )
        corrected_tail = [
            replace(row, segment=anchor.segment + row.segment) for row in tail
        ]
        if existing_tail != corrected_tail:
            db.execute("DELETE FROM daily_prices WHERE trade_date >= ?", (str(start),))
            insert_prices(db, corrected_tail)
        merged = [row for row in kept if row.trade_date < start] + corrected_tail
        revised_closes = {
            day for day, row in revised.items() if row.close != by_date[day].close
        }
        late_closes = {
            row.trade_date for row in new if row.trade_date < kept[-1].trade_date
        }
        affected = _affected_forecasts(kept, revised_closes) | _affected_forecasts(
            merged, revised_closes | late_closes
        )
        update_facts(db, merged, affected)
        completed = datetime.now(UTC).isoformat()
        result = Refresh(
            "iss", str(merged[-1].trade_date), completed, completed, len(new)
        )
        db.execute(
            """INSERT INTO refresh_state VALUES (1, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET attempted_at=excluded.attempted_at,
            updated_at=excluded.updated_at, status=excluded.status, latest_date=excluded.latest_date""",
            (completed, completed, result.status, result.latest_date),
        )
    for row in revised.values():
        previous = by_date[row.trade_date]
        fields = ", ".join(
            name.upper()
            for name in PRICE_FIELDS
            if getattr(row, name) != getattr(previous, name)
        )
        LOG.warning(
            "ISS: исправлены сохранённые поля за %s: %s", row.trade_date, fields
        )
    LOG.info(
        "ISS: принято %s строк, последнее закрытие %s",
        result.added,
        result.latest_date,
    )
    return result


def refresh_history(
    database: Path,
    *,
    today: date | None = None,
    ca_file: Path = DEFAULT_CA_FILE,
    fetch=fetch_history,
    calendar_path: Path = DEFAULT_CALENDAR,
) -> Refresh:
    day = today if today is not None else moscow_today()
    try:
        try:
            return _refresh_once(database, day, ca_file, fetch, calendar_path)
        except _ConcurrentRevision as error:
            LOG.info("Повтор запроса ISS после параллельной правки: %s", error)
            return _refresh_once(
                database, day, ca_file, fetch, calendar_path, retry=True
            )
    except (OSError, HistoryError) as error:
        LOG.warning("Выгрузка ISS не обновлена: %s", error)
        with store(database) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute(
                """INSERT INTO refresh_state VALUES (1, ?, NULL, 'cache',
                (SELECT max(trade_date) FROM daily_prices))
                ON CONFLICT(id) DO UPDATE SET attempted_at=excluded.attempted_at, status='cache',
                latest_date=excluded.latest_date""",
                (datetime.now(UTC).isoformat(),),
            )
        return refresh_state(database)


def _published_forecast(db: sqlite3.Connection, release: Release) -> Forecast | None:
    record = db.execute(
        """SELECT as_of_date, model_version, method, prediction_pct, baseline_pct,
            historical_percentile FROM forecasts
            WHERE as_of_date=(SELECT MAX(trade_date) FROM daily_prices) AND model_version=?""",
        (release.version,),
    ).fetchone()
    if record is None:
        return None
    return Forecast(
        **(dict(record) | {"as_of_date": date.fromisoformat(record["as_of_date"])})
    )


def _current_forecast(db: sqlite3.Connection, release: Release) -> Forecast:
    existing = _published_forecast(db, release)
    if existing is not None:
        return existing
    forecast = predict_latest(price_rows(db), release)
    status = db.execute("SELECT status FROM refresh_state WHERE id=1").fetchone()
    db.execute(
        """INSERT INTO forecasts (as_of_date, model_version, method, published_at_utc,
        prediction_pct, baseline_pct, historical_percentile, source)
        VALUES (:as_of_date, :model_version, :method, :published_at_utc,
        :prediction_pct, :baseline_pct, :historical_percentile, :source)""",
        asdict(forecast)
        | {
            "as_of_date": forecast.as_of_date.isoformat(),
            "published_at_utc": datetime.now(UTC).isoformat(),
            "source": status["status"] if status else "snapshot",
        },
    )
    LOG.info("Прогноз %s опубликован для %s", release.version, forecast.as_of_date)
    return forecast


def current_forecast(database: Path, release: Release) -> Forecast:
    with store(database) as db, db:
        db.execute("BEGIN IMMEDIATE")
        return _current_forecast(db, release)


def _forecast_log(db: sqlite3.Connection) -> pd.DataFrame:
    return pd.read_sql_query(
        "SELECT * FROM forecasts ORDER BY as_of_date, model_version", db
    )


def forecast_log(database: Path) -> pd.DataFrame:
    with store(database) as db:
        return _forecast_log(db)


def dashboard_snapshot(
    database: Path, release: Release
) -> tuple[Refresh, Forecast | None, pd.DataFrame, str | None]:
    with store(database) as db, db:
        db.execute("BEGIN")
        prediction = _published_forecast(db, release)
        problem = None
        if prediction is None:
            db.rollback()
            db.execute("BEGIN IMMEDIATE")
            try:
                prediction = _current_forecast(db, release)
            except ValueError as error:
                problem = str(error)
        return _refresh_state(db), prediction, _forecast_log(db), problem


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE)
    parser.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT)
    parser.add_argument("--artifacts", type=Path, default=DEFAULT_ARTIFACTS)
    parser.add_argument("--ca-file", type=Path, default=DEFAULT_CA_FILE)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    initialize(args.database, args.snapshot)
    state = (
        refresh_state(args.database)
        if args.offline
        else refresh_history(args.database, ca_file=args.ca_file)
    )
    forecast = current_forecast(args.database, load_release(args.artifacts))
    print(
        json.dumps(
            {"forecast": asdict(forecast), "data": asdict(state)},
            default=str,
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
