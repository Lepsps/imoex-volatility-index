"""Check official closes, compute live forecasts and preserve their outcomes."""

import argparse
import hashlib
import json
import logging
import sqlite3
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from datetime import UTC, date, datetime, timedelta
from itertools import pairwise
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

import pandas as pd

from imoex import ROOT
from imoex.market.download import read_snapshot
from imoex.market.iss import (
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
from imoex.ml.features import (
    DEFAULT_SNAPSHOT,
    HORIZON,
    build_features,
    build_targets,
    resegment_history,
    snapshot_breaks,
    training_history,
)
from imoex.service.storage import SCHEMA as SCHEMA
from imoex.service.storage import insert_prices, price_rows, refresh_guard, store
from imoex.volatility.release import Release, load_release
from imoex.volatility.release import active_version as active_version
from imoex.volatility.release import verify_release_reports as verify_release_reports
from imoex.volatility.train import (
    DEFAULT_ARTIFACTS,
    predict_nonnegative,
)

DEFAULT_DATABASE = ROOT / "runtime" / "forecast.sqlite3"
MOSCOW = ZoneInfo("Europe/Moscow")
LOG = logging.getLogger(__name__)
PRICE_FIELDS = ("open", "high", "low", "close")
PublicationStatus = Literal["pending", "on_time", "late", "unknown"]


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
    schedule = dict(calendar) | dict.fromkeys(closed, False)
    _respect_snapshot(db, rows, schedule)
    revised = resegment_history(rows, schedule, breaks)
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


def _respect_snapshot(db, rows, schedule):
    # A complete source schedule is authoritative only inside its original period.
    state = db.execute(
        "SELECT * FROM snapshot_state JOIN snapshot_schedule USING(id) WHERE id=1"
    ).fetchone()
    if state and state["complete"]:
        cutoff = date.fromisoformat(state["last_date"])
        for row in rows:
            if row.trade_date <= cutoff:
                schedule[row.trade_date] = True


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
        complete = False
        if not rows:
            rows, metadata = training_history(snapshot, calendar=calendar)
            if not rows:
                raise ValueError("Стартовый снимок закрытий пуст")
            insert_prices(db, rows)
            complete = bool(metadata.get("expected_calendar_supplied"))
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
        if not db.execute("SELECT id FROM snapshot_schedule").fetchone():
            if initial_calendar is None:
                cutoff = db.execute("SELECT last_date FROM snapshot_state").fetchone()[
                    0
                ]
                try:
                    original, source = read_snapshot(snapshot)
                except (OSError, ValueError):
                    original, source = [], {}
                prefix = [
                    replace(r, segment=0) for r in rows if str(r.trade_date) <= cutoff
                ]
                complete = bool(
                    source.get("expected_calendar_supplied")
                ) and prefix == [replace(r, segment=0) for r in original]
            db.execute("INSERT INTO snapshot_schedule VALUES(1,?)", (int(complete),))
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
    from imoex.direction.service import update_outcomes

    update_outcomes(db, rows, affected)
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
    reconcile_from: date | None = None,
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
    start = before[max(0, len(before) - 25)].trade_date
    if reconcile_from is not None:
        start = min(
            start,
            max(
                (r.trade_date for r in before if r.trade_date <= reconcile_from),
                default=before[0].trade_date,
            ),
        )
    snapshot_end = date.fromisoformat(snapshot["last_date"]) if snapshot else start
    for previous, row in pairwise(before):
        if row.trade_date > snapshot_end and previous.segment != row.segment:
            # Retry from before the earliest unresolved gap in the live tail.
            start = min(start, previous.trade_date)
            break
    if retry:
        day = max(day, before[-1].trade_date)
    if day < before[-1].trade_date:
        raise ValueError(
            "Дата обновления предшествует последнему сохранённому закрытию"
        )
    first_covered, last_covered = calendar_coverage(calendar)
    live_start = before[-1].trade_date
    if live_start < first_covered or day > last_covered:
        LOG.warning(
            "Период обновления %s — %s выходит за непрерывное покрытие календаря %s — %s. "
            "Для неизвестных дней применяются консервативные правила",
            live_start,
            day,
            first_covered,
            last_covered,
        )

    elif last_covered - day <= timedelta(days=30):
        LOG.warning("Подтверждённое расписание истекает %s", last_covered)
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
        remembered = db.execute(
            "SELECT closed FROM calendar_state WHERE id=1"
        ).fetchone()
        calendar.update(
            {date.fromisoformat(d): False for d in json.loads(remembered[0])}
        )
        _respect_snapshot(db, existing_tail, calendar)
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
    reconcile_from: date | None = None,
    calendar_path: Path = DEFAULT_CALENDAR,
) -> Refresh:
    day = today if today is not None else moscow_today()
    try:
        try:
            return _refresh_once(
                database,
                day,
                ca_file,
                fetch,
                calendar_path,
                reconcile_from=reconcile_from,
            )
        except _ConcurrentRevision as error:
            LOG.info("Повтор запроса ISS после параллельной правки: %s", error)
            return _refresh_once(
                database,
                day,
                ca_file,
                fetch,
                calendar_path,
                retry=True,
                reconcile_from=reconcile_from,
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
    database: Path,
    release: Release,
    *,
    include_direction=False,
    demo_direction=None,
    include_prices=False,
):
    from imoex.direction import service as ds

    bundle = ds.optional_bundle(demo_direction) if include_direction else None
    with store(database) as db, db:
        db.execute("BEGIN")
        prediction = _published_forecast(db, release)
        problem = None
        needs_direction = (
            bundle
            and not demo_direction
            and not db.execute(
                """SELECT 1 FROM direction_forecasts WHERE as_of_date=(SELECT max(trade_date) FROM daily_prices)
            AND model_version=? AND published_at_utc IS NOT NULL""",
                (bundle.version,),
            ).fetchone()
        )
        if prediction is None or needs_direction:
            db.rollback()
            db.execute("BEGIN IMMEDIATE")
            try:
                prediction = _current_forecast(db, release)
            except ValueError as error:
                problem = str(error)
        state = _refresh_state(db)
        result = state, prediction, _forecast_log(db), problem
        if include_direction:
            result = (
                *result,
                ds.dashboard(db, state.latest_date, bundle, demo_direction is not None),
            )
        if include_prices:
            return *result, price_rows(db)
        return result


def daily(
    database,
    day,
    *,
    fetch=fetch_history,
    ca_file=DEFAULT_CA_FILE,
    artifacts=DEFAULT_ARTIFACTS,
    direction_root=None,
    shadow=False,
    offline=False,
    reconcile_from=None,
):
    from imoex.direction import service as ds

    calendar = read_main_session_calendar()
    if (
        not offline
        and not calendar.get(day, day.weekday() < 5)
        and reconcile_from is None
    ):
        return {"status": "closed"}
    with refresh_guard(database) as acquired:
        if not acquired:
            return {"status": "busy"}
        previous = refresh_state(database)
        recent = (
            previous.status == "iss"
            and previous.latest_date == str(day)
            and previous.updated_at
            and datetime.now(UTC) - datetime.fromisoformat(previous.updated_at)
            < timedelta(seconds=15)
        )
        state = (
            previous
            if offline or (recent and not reconcile_from)
            else refresh_history(
                database,
                today=day,
                fetch=fetch,
                ca_file=ca_file,
                reconcile_from=reconcile_from,
            )
        )
        if not offline and (state.latest_date != str(day) or state.status != "iss"):
            return {
                "status": "waiting",
                "last": state.latest_date,
                "source": state.status,
            }
        bundle = None
        issue = None
        try:
            if (
                direction_root
                and (direction_root / "metadata.json").is_file()
                and shadow
            ):
                bundle = ds.load_bundle(direction_root, True)
            else:
                bundle = ds.from_pointer(direction_root or ds.DEFAULT, shadow)
        except Exception as error:
            issue = type(error).__name__
            LOG.warning("Направление недоступно: %s", error)
        with store(database) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if _refresh_state(db).latest_date != state.latest_date:
                return {"status": "waiting"}
            cutoff = db.execute("SELECT last_date FROM snapshot_state").fetchone()[0]
            missed = [
                r[0]
                for r in db.execute(
                    "SELECT trade_date FROM daily_prices WHERE trade_date>? AND trade_date<? AND trade_date NOT IN (SELECT as_of_date FROM forecasts) ORDER BY trade_date",
                    (cutoff, state.latest_date),
                )
            ]
            volatility = None
            try:
                volatility = asdict(_current_forecast(db, load_release(artifacts)))
            except ValueError as exc:
                LOG.warning("Волатильность недоступна: %s", exc)
            direction = None
            if bundle:
                db.execute("SAVEPOINT direction")
                try:
                    origin = (
                        "offline" if offline else "shadow" if shadow else "published"
                    )
                    direction = ds.record(db, bundle, origin, state.latest_date)
                except sqlite3.Error:
                    raise
                except Exception as error:
                    db.execute("ROLLBACK TO direction")
                    issue = type(error).__name__
                    LOG.warning("Расчёт направления пропущен: %s", error)
                db.execute("RELEASE direction")
        observations = None
        if bundle:
            try:
                with store(database) as db, db:
                    db.execute("BEGIN")
                    observations = ds.observation_report(db, bundle, state.latest_date)
            except Exception:
                LOG.exception("Отчёт о наблюдениях недоступен")
        return dict(
            status="ready" if volatility and (direction or not shadow) else "partial",
            forecast=volatility,
            direction=direction,
            direction_issue=issue,
            observations=observations,
            data=asdict(state),
            missed=missed,
            calendar_end=str(max(calendar)),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=DEFAULT_DATABASE)
    parser.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT)
    parser.add_argument("--artifacts", type=Path, default=DEFAULT_ARTIFACTS)
    parser.add_argument("--ca-file", type=Path, default=DEFAULT_CA_FILE)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--daily", action="store_true")
    parser.add_argument("--shadow", action="store_true")
    parser.add_argument("--direction-artifacts", type=Path)
    parser.add_argument("--reconcile-from", type=date.fromisoformat)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    initialize(args.database, args.snapshot)
    if args.daily or args.shadow or args.direction_artifacts or args.reconcile_from:
        result = daily(
            args.database,
            moscow_today(),
            artifacts=args.artifacts,
            ca_file=args.ca_file,
            direction_root=args.direction_artifacts,
            shadow=args.shadow,
            offline=args.offline,
            reconcile_from=args.reconcile_from,
        )
        print(json.dumps(result, default=str, ensure_ascii=False))
        if result["status"] in {"waiting", "busy", "partial"}:
            raise SystemExit(2)
        return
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
