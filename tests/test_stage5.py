import sqlite3
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import date, datetime
from http.client import IncompleteRead
from io import BytesIO
from threading import Event

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from imoex.market.download import save_snapshot
from imoex.market.iss import DailyPrice, iss_reader
from imoex.ml.features import training_history
from imoex.service import forecast
from imoex.service.forecast import (
    current_forecast,
    forecast_log,
    history,
    initialize,
    insert_prices,
    load_release,
    refresh_history,
    refresh_state,
    store,
)


@pytest.fixture(scope="module")
def release():
    return load_release()


@pytest.fixture
def seeded(tmp_path):
    rows = [
        DailyPrice(day.date(), "SNDX", 1, "iss_main", 100, 102, 98, 100)
        for day in pd.bdate_range(end="2026-11-27", periods=23)
    ]
    return seed_database(tmp_path, rows), rows


def seed_database(tmp_path, rows):
    snapshot = tmp_path / "snapshot.csv"
    database = tmp_path / "forecast.sqlite3"
    save_snapshot(snapshot, rows, {"expected_calendar_supplied": True})
    initialize(database, snapshot)
    return database


def quote(day, close):
    return DailyPrice(
        date.fromisoformat(day),
        "SNDX",
        1,
        "iss_main",
        close,
        close + 2,
        close - 2,
        close,
    )


def deliver(database, *rows):
    return refresh_history(
        database,
        today=rows[-1].trade_date,
        fetch=lambda start, end, *, ca_file: (
            [r for r in history(database) if start <= r.trade_date < rows[0].trade_date]
            + list(rows)
        ),
    )


def test_weekend_refetch_includes_anchor_and_next_session_appends_once(seeded, release):
    database, initial = seeded
    anchor = initial[-1]
    friday_forecast = current_forecast(database, release)
    sunday = date(2026, 11, 29)
    requests = []

    def fetch(start, end, *, ca_file):
        requests.append((start, end))
        return initial

    weekend = refresh_history(database, today=sunday, fetch=fetch)
    assert requests == [(initial[0].trade_date, sunday)]
    assert weekend.status == "iss" and weekend.added == 0
    assert weekend.latest_date == "2026-11-27"
    assert history(database) == initial
    assert current_forecast(database, release) == friday_forecast
    assert len(forecast_log(database)) == 1

    monday = quote("2026-11-30", 101)
    assert deliver(database, anchor, monday).added == 1
    assert deliver(database, monday).added == 0
    assert history(database) == [*initial, monday]
    assert current_forecast(database, release).as_of_date == monday.trade_date
    assert len(forecast_log(database)) == 2


@pytest.mark.parametrize("failure", ["missing_anchor", "network", "conflicting_anchor"])
def test_invalid_refresh_preserves_cache_and_last_success(seeded, release, failure):
    database, initial = seeded
    monday = quote("2026-11-30", 101)
    tuesday = quote("2026-12-01", 102)
    successful = deliver(database, initial[-1], monday)
    published = current_forecast(database, release)

    def fetch(start, end, *, ca_file):
        if failure == "missing_anchor":
            return [tuesday]
        if failure == "network":
            raise OSError("offline")
        return [replace(monday, board="OTHER"), tuesday]

    failure_state = refresh_history(database, today=tuesday.trade_date, fetch=fetch)

    assert failure_state == refresh_state(database)
    assert failure_state.status == "cache" and failure_state.added == 0
    assert failure_state.updated_at == successful.updated_at
    assert failure_state.attempted_at > successful.attempted_at
    assert failure_state.latest_date == str(monday.trade_date)
    assert history(database) == [*initial, monday]
    assert current_forecast(database, release) == published


def test_overlapping_refreshes_merge_against_the_committed_cache(seeded):
    database, initial = seeded
    anchor = initial[-1]
    monday = quote("2026-11-30", 101)
    tuesday = quote("2026-12-01", 102)
    request_started = Event()
    reply_ready = Event()

    def slower_fetch(start, end, *, ca_file):
        assert (start, end) == (initial[0].trade_date, tuesday.trade_date)
        request_started.set()
        assert reply_ready.wait(timeout=5)
        return [*initial, monday, tuesday]

    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(
            refresh_history, database, today=tuesday.trade_date, fetch=slower_fetch
        )
        try:
            assert request_started.wait(timeout=5)
            assert deliver(database, anchor, monday).added == 1
        finally:
            reply_ready.set()
        later = pending.result(timeout=5)

    assert later.status == "iss" and later.added == 1
    assert history(database) == [*initial, monday, tuesday]
    assert refresh_state(database).latest_date == str(tuesday.trade_date)


class FixedPrediction:
    def predict(self, frame):
        return [12.0] * len(frame)


def test_published_forecast_is_immutable_per_date_and_model_version(seeded, release):
    database, _ = seeded
    first = current_forecast(database, release)
    original_log = forecast_log(database)
    changed = replace(release, model=FixedPrediction())
    assert current_forecast(database, changed) == first
    assert_frame_equal(forecast_log(database), original_log)

    next_version = "f" * 16
    other_release = replace(
        changed, metadata={**changed.metadata, "model_version": next_version}
    )
    second = current_forecast(database, other_release)

    assert second.as_of_date == first.as_of_date
    assert second.model_version == next_version
    assert second.prediction_pct == 12.0
    assert set(forecast_log(database)["model_version"]) == {
        release.version,
        next_version,
    }


def test_fact_appears_after_five_future_closes_and_preserves_published_estimate(
    seeded, release
):
    database, initial = seeded
    published = current_forecast(database, release)
    original = forecast_log(database).iloc[0]
    anchor = initial[-1]
    next_closes = [
        ("2026-11-30", 101),
        ("2026-12-01", 99.99),
        ("2026-12-02", 100.9899),
        ("2026-12-03", 99.980001),
        ("2026-12-04", 100.97980101),
    ]

    for completed, (day, close) in enumerate(next_closes, start=1):
        new = quote(day, close)
        assert deliver(database, anchor, new).added == 1
        anchor = new
        logged = forecast_log(database).iloc[0]
        assert logged["completed"] == completed
        assert logged["prediction_pct"] == published.prediction_pct
        assert logged["published_at_utc"] == original["published_at_utc"]
        if completed < 5:
            assert pd.isna(logged["target_end"]) and pd.isna(logged["actual_pct"])
            assert pd.isna(logged["target_start"])
        else:
            assert logged["target_start"] == "2026-11-30"
            assert logged["target_end"] == "2026-12-04"
            assert logged["actual_pct"] == pytest.approx(1.0)

    completed_log = forecast_log(database)
    assert deliver(database, anchor).added == 0
    assert_frame_equal(forecast_log(database), completed_log)


def test_published_model_matches_retrospective_forecast_on_same_history_prefix(
    tmp_path, release
):
    expected = pd.read_csv(release.directory / "test_predictions.csv").iloc[17]
    day = date.fromisoformat(expected["as_of_date"])
    rows, _ = training_history()
    database = seed_database(tmp_path, [row for row in rows if row.trade_date <= day])

    fresh = current_forecast(database, release)

    assert fresh.as_of_date == day
    assert fresh.model_version == release.version
    assert fresh.prediction_pct == pytest.approx(
        expected["prediction_pct"], rel=0, abs=1e-12
    )
    assert fresh.baseline_pct == pytest.approx(
        expected["baseline_pct"], rel=0, abs=1e-12
    )
    published = forecast_log(database).iloc[0]
    assert published["completed"] == 0 and pd.isna(published["actual_pct"])


def test_late_close_restores_continuity_and_completes_published_forecast(
    seeded, release
):
    database, initial = seeded
    friday = initial[-1]
    published = current_forecast(database, release)
    next_week = [
        quote("2026-11-30", 101.0),
        quote("2026-12-01", 102.01),
        quote("2026-12-02", 103.0301),
        quote("2026-12-03", 104.060401),
        quote("2026-12-04", 105.10100501),
    ]
    assert deliver(database, friday, *next_week[1:]).added == 4
    assert forecast_log(database).iloc[0]["completed"] == 0
    with pytest.raises(ValueError, match="непрерывной истории"):
        current_forecast(database, release)

    def repaired_archive(start, end, *, ca_file):
        return [row for row in [*initial, *next_week] if start <= row.trade_date <= end]

    repaired = refresh_history(
        database, today=next_week[-1].trade_date, fetch=repaired_archive
    )
    assert repaired.added == 1
    assert history(database) == [*initial, *next_week]
    journal = forecast_log(database).iloc[0]
    assert journal["prediction_pct"] == published.prediction_pct
    assert journal["completed"] == 5
    assert journal["target_end"] == "2026-12-04"
    assert journal["actual_pct"] == pytest.approx(1.0)
    assert current_forecast(database, release).as_of_date == next_week[-1].trade_date


def test_truncated_http_response_preserves_last_success(seeded, monkeypatch):
    database, initial = seeded
    successful = deliver(database, initial[-1])
    attempts = 0

    class TruncatedBody(BytesIO):
        def read(self, *args):
            raise IncompleteRead(b'{"history":', 50)

    def truncated_response(*args, **kwargs):
        nonlocal attempts
        attempts += 1
        return TruncatedBody()

    monkeypatch.setattr(
        "imoex.market.iss.iss_reader", lambda _ca_file: iss_reader(None)
    )
    monkeypatch.setattr("imoex.market.iss.urlopen", truncated_response)
    monkeypatch.setattr("imoex.market.iss.time.sleep", lambda seconds: None)
    result = refresh_history(database, today=date(2026, 11, 29))
    assert attempts == 2
    assert result.status == "cache"
    assert result.updated_at == successful.updated_at
    assert history(database) == initial


def test_calendar_migrates_existing_database_without_republishing(tmp_path, release):
    start = [
        quote(str(day.date()), 100)
        for day in pd.bdate_range(end="2026-12-30", periods=23)
    ]
    database = seed_database(tmp_path, start)
    old = current_forecast(database, release)
    with store(database) as db, db:
        db.execute("DROP TABLE IF EXISTS calendar_state")
        insert_prices(
            db,
            [
                replace(quote(day, 101), segment=1)
                for day in (
                    "2027-01-04",
                    "2027-01-05",
                    "2027-01-06",
                    "2027-01-08",
                    "2027-01-11",
                )
            ],
        )
    initialize(database, tmp_path / "snapshot.csv")
    rows = history(database)
    assert rows[-1].segment == rows[-6].segment
    published = forecast_log(database)
    record = published.iloc[0]
    assert record["prediction_pct"] == old.prediction_pct
    assert record["target_end"] == "2027-01-11"
    initialize(database, tmp_path / "snapshot.csv")
    assert_frame_equal(published, forecast_log(database))


def test_calendar_respects_complete_schedule_in_saved_snapshot(tmp_path):
    start = [
        quote(str(day.date()), 100)
        for day in pd.bdate_range("2026-10-26", "2026-10-30")
    ]
    rows = [row for row in start if row.trade_date != date(2026, 10, 28)]
    database = seed_database(tmp_path, rows)
    assert history(database) == rows


@pytest.mark.parametrize("manual_metadata", [{}, {"manual_breaks": [None]}])
def test_calendar_migration_preserves_historical_breaks_without_provenance(
    tmp_path, caplog, manual_metadata
):
    rows = [quote("2026-11-30", 100), replace(quote("2026-12-02", 101), segment=1)]
    snapshot = tmp_path / "snapshot.csv"
    database = tmp_path / "forecast.sqlite3"
    calendar = tmp_path / "calendar.csv"
    calendar.write_text(
        "trade_date,kind,source\n2026-12-01,no_main_session,https://www.moex.com/calendar\n"
    )
    save_snapshot(
        snapshot, rows, {"expected_calendar_supplied": False} | manual_metadata
    )
    with store(database) as db, db:
        insert_prices(db, rows)
    initialize(database, snapshot, calendar_path=calendar)
    assert history(database) == rows
    assert "исторические границы" in caplog.text
    if not manual_metadata:
        assert (
            training_history(snapshot, calendar={date(2026, 12, 1): False})[0] == rows
        )


def test_refresh_does_not_apply_response_under_outdated_calendar(tmp_path):
    friday, wednesday = quote("2026-11-30", 100), quote("2026-12-02", 101)
    database = seed_database(tmp_path, [friday])
    old = tmp_path / "old.csv"
    old.write_text(
        "trade_date,kind,source\n2026-12-01,no_main_session,https://www.moex.com/calendar\n"
    )
    new = tmp_path / "new.csv"
    new.write_text(old.read_text().replace("no_main_session", "main_session"))

    def fetch(start, end, *, ca_file):
        initialize(database, tmp_path / "snapshot.csv", calendar_path=new)
        return [friday, wednesday]

    refresh_history(
        database, today=wednesday.trade_date, fetch=fetch, calendar_path=old
    )
    rows = history(database)
    assert rows == [friday] or rows[-1].segment != rows[0].segment


def test_calendar_migration_does_not_infer_closed_days_without_snapshot(tmp_path):
    friday, monday = quote("2026-11-27", 100), quote("2026-11-30", 101)
    database = tmp_path / "forecast.sqlite3"
    calendar = tmp_path / "calendar.csv"
    calendar.write_text(
        "trade_date,kind,source\n2026-11-28,main_session,https://www.moex.com/calendar\n"
    )
    with store(database) as db, db:
        insert_prices(db, [friday, monday])
    initialize(database, tmp_path / "not_saved.csv", calendar_path=calendar)
    assert history(database) == [friday, replace(monday, segment=1)]


def test_calendar_file_is_checked_again_after_network_response(tmp_path):
    start, end = quote("2026-11-30", 100), quote("2026-12-02", 101)
    database = seed_database(tmp_path, [start])
    calendar = tmp_path / "calendar.csv"
    calendar.write_text(
        "trade_date,kind,source\n2026-12-01,no_main_session,https://www.moex.com/calendar\n"
    )

    def fetch(*args, **kwargs):
        calendar.write_text(
            calendar.read_text().replace("no_main_session", "main_session")
        )
        return [start, end]

    refresh_history(database, today=end.trade_date, fetch=fetch, calendar_path=calendar)
    rows = history(database)
    assert rows == [start] or rows[-1].segment != rows[0].segment


def test_first_january_session_gives_immediate_forecast_and_five_close_fact(
    tmp_path, release
):
    start = [
        quote(str(day.date()), 100)
        for day in pd.bdate_range(end="2026-12-30", periods=23)
    ]
    database = seed_database(tmp_path, start)
    before = current_forecast(database, release)
    january = [
        quote(day, 100 + idx)
        for idx, day in enumerate(
            ("2027-01-04", "2027-01-05", "2027-01-06", "2027-01-08", "2027-01-11"), 1
        )
    ]
    assert deliver(database, start[-1], january[0]).added == 1
    assert current_forecast(database, release).as_of_date == january[0].trade_date
    original = forecast_log(database).iloc[0].copy()
    assert original["completed"] == 1
    for current, following in zip(january, january[1:]):
        assert deliver(database, current, following).added == 1
    record = forecast_log(database).iloc[0]
    assert record["prediction_pct"] == before.prediction_pct
    assert record["published_at_utc"] == original["published_at_utc"]
    assert record["completed"] == 5
    assert record["target_end"] == "2027-01-11"
    assert record["actual_pct"] > 0


@pytest.mark.parametrize("manual_break", [False, True])
def test_january_backfill_repairs_missing_session_and_respects_manual_break(
    tmp_path, release, manual_break
):
    start = [
        quote(str(day.date()), 100)
        for day in pd.bdate_range(end="2026-12-30", periods=23)
    ]
    snapshot, database = tmp_path / "snapshot.csv", tmp_path / "forecast.sqlite3"
    save_snapshot(
        snapshot, start, {"manual_breaks": ["2027-01-04"] if manual_break else []}
    )
    initialize(database, snapshot)
    current_forecast(database, release)
    january = [
        quote(day, 101)
        for day in (
            "2027-01-04",
            "2027-01-05",
            "2027-01-06",
            "2027-01-08",
            "2027-01-11",
        )
    ]
    assert deliver(database, start[-1], january[0], *january[2:]).added == 4
    assert pd.isna(forecast_log(database).iloc[0]["target_end"])
    with pytest.raises(ValueError, match="непрерывной истории"):
        current_forecast(database, release)
    assert (
        refresh_history(
            database,
            today=january[-1].trade_date,
            fetch=lambda first, last, *, ca_file: [
                row for row in [*start, *january] if first <= row.trade_date <= last
            ],
        ).added
        == 1
    )
    target = forecast_log(database).iloc[0]["target_end"]
    if manual_break:
        assert pd.isna(target)
        assert history(database)[-5].segment > history(database)[-6].segment
    else:
        assert target == "2027-01-11"
        assert history(database) == [*start, *january]


@pytest.mark.parametrize(
    ("anchor_day", "next_day"),
    [("2026-11-27", "2026-12-01"), ("2027-01-29", "2027-02-02")],
)
def test_refresh_warns_outside_contiguous_calendar_coverage_with_conservative_fallback(
    tmp_path, caplog, anchor_day, next_day
):
    anchor, latest = quote(anchor_day, 100), quote(next_day, 101)
    database = seed_database(tmp_path, [anchor])
    result = refresh_history(
        database,
        today=latest.trade_date,
        calendar_path=forecast.DEFAULT_CALENDAR.with_name("ridge_calendar.csv"),
        fetch=lambda *a, **k: [anchor, latest],
    )
    assert result.status == "iss"
    assert history(database) == [anchor, replace(latest, segment=1)]
    assert f"{anchor_day} — {next_day}" in caplog.text
    assert "2026-12-01" in caplog.text and "2027-01-31" in caplog.text


def test_valid_high_revision_and_next_close_are_applied_once(seeded):
    database, initial = seeded
    corrected = replace(initial[-1], high=104)
    following = quote("2026-11-30", 101)

    def archived(start, end, *, ca_file):
        return [
            row
            for row in (*initial[:-1], corrected, following)
            if start <= row.trade_date <= end
        ]

    result = refresh_history(database, today=following.trade_date, fetch=archived)
    assert result.status == "iss"
    assert result.latest_date == "2026-11-30" and result.added == 1
    assert history(database) == [*initial[:-1], corrected, following]
    repeated = refresh_history(database, today=following.trade_date, fetch=archived)
    assert repeated.status == "iss" and repeated.added == 0
    assert history(database) == [*initial[:-1], corrected, following]


def test_iss_revisions_preserve_omitted_ohlc_and_log_changed_fields(seeded, caplog):
    database, initial = seeded
    anchor = initial[-1]
    correction = replace(anchor, open=None, high=105, low=None)
    assert deliver(database, correction).status == "iss"
    assert history(database)[-1] == replace(anchor, high=105)
    assert "2026-11-27" in caplog.text and "HIGH" in caplog.text


@pytest.mark.parametrize("bad_response", ["conflicting_rows", "invalid_merged_range"])
def test_iss_rejects_conflicts_before_applying_any_correction(seeded, bad_response):
    database, initial = seeded
    anchor = initial[-1]
    following = quote("2026-11-30", 101)
    packet = (
        [anchor, replace(anchor, high=105), following]
        if bad_response == "conflicting_rows"
        else [replace(anchor, open=None, high=99, low=None, close=99), following]
    )
    assert deliver(database, *packet).status == "cache"
    assert history(database) == initial


def test_concurrent_revision_reloads_once_from_current_anchor(seeded):
    database, initial = seeded
    old_anchor = initial[-1]
    corrected = replace(old_anchor, high=105)
    monday = quote("2026-11-30", 101)
    tuesday = quote("2026-12-01", 102)
    started, release_packet = Event(), Event()
    requests = []

    def slower(start, end, *, ca_file):
        requests.append((start, end))
        if len(requests) == 1:
            started.set()
            assert release_packet.wait(timeout=5)
            return [*initial, monday, tuesday]
        return [*initial[:-1], corrected, monday, tuesday]

    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(
            refresh_history, database, today=tuesday.trade_date, fetch=slower
        )
        try:
            assert started.wait(timeout=5)
            assert deliver(database, corrected, monday).status == "iss"
        finally:
            release_packet.set()
        assert first.result(timeout=5).added == 1

    assert requests == [
        (initial[0].trade_date, tuesday.trade_date),
        (initial[0].trade_date, tuesday.trade_date),
    ]
    assert history(database) == [*initial[:-1], corrected, monday, tuesday]


def test_revised_close_recalculates_completed_fact_without_republishing(
    seeded, release
):
    database, initial = seeded
    current_forecast(database, release)
    closes = [
        quote(day, 100)
        for day in (
            "2026-11-30",
            "2026-12-01",
            "2026-12-02",
            "2026-12-03",
            "2026-12-04",
        )
    ]
    assert deliver(database, initial[-1], *closes).status == "iss"
    before = forecast_log(database)
    assert before.iloc[0]["actual_pct"] == 0

    assert deliver(database, replace(closes[-1], close=102)).status == "iss"
    after = forecast_log(database)
    assert after.iloc[0]["actual_pct"] == pytest.approx((4 / 5) ** 0.5)
    assert_frame_equal(
        before.drop(columns="actual_pct"), after.drop(columns="actual_pct")
    )


@pytest.mark.parametrize("also_revise_close", [False, True])
def test_late_official_session_updates_old_completed_window(
    tmp_path, release, also_revise_close, monkeypatch
):
    # This fixture simulates a late Saturday price outside the verified calendar.
    monkeypatch.setattr(
        forecast, "read_main_session_calendar", lambda path: {date(2027, 1, 1): False}
    )
    start = [
        quote(str(day.date()), 100)
        for day in pd.bdate_range(end="2027-02-01", periods=23)
    ]
    database = seed_database(tmp_path, start)
    observed = [
        quote(str(day.date()), 100)
        for day in pd.bdate_range("2027-02-03", "2027-03-10")
    ]
    assert deliver(database, start[-1], *observed).status == "iss"
    current_forecast(database, release)
    next_closes = [
        quote(str(day.date()), 100)
        for day in pd.bdate_range("2027-03-11", "2027-03-17")
    ]
    assert deliver(database, start[-1], *observed, *next_closes).status == "iss"
    first = forecast_log(database)
    assert first.iloc[0]["target_end"] == "2027-03-17"
    assert first.iloc[0]["actual_pct"] == 0

    late = quote("2027-03-13", 101)
    if also_revise_close:
        next_closes[-1] = replace(next_closes[-1], close=102)
    assert deliver(database, start[-1], *observed, late, *next_closes).added == 1
    updated = forecast_log(database)
    assert updated.iloc[0]["target_end"] == "2027-03-16"
    assert updated.iloc[0]["actual_pct"] == pytest.approx(
        ((1 + (100 / 101 * 100 - 100) ** 2) / 5) ** 0.5
    )
    assert_frame_equal(
        first.drop(columns=["target_end", "actual_pct"]),
        updated.drop(columns=["target_end", "actual_pct"]),
    )


def test_second_concurrent_revision_preserves_last_verified_price(seeded):
    database, initial = seeded
    anchor = initial[-1]
    middle, latest = replace(anchor, high=104), replace(anchor, high=105)
    verified = []

    def stale_fetch(start, end, *, ca_file):
        assert start == initial[0].trade_date and end == anchor.trade_date
        if not verified:
            verified.append(deliver(database, middle))
            return initial
        assert len(verified) == 1
        verified.append(deliver(database, latest))
        return [*initial[:-1], middle]

    state = refresh_history(database, today=anchor.trade_date, fetch=stale_fetch)
    assert [attempt.status for attempt in verified] == ["iss", "iss"]
    assert state.status == "cache" and state.added == 0
    assert state.latest_date == anchor.trade_date.isoformat()
    assert state.updated_at == verified[-1].updated_at
    assert history(database) == [*initial[:-1], latest]


def test_identical_refresh_does_not_log_a_second_correction(seeded, caplog):
    database, initial = seeded
    revised = replace(initial[-1], high=104)
    assert deliver(database, revised).status == "iss"
    assert deliver(database, revised).added == 0
    assert caplog.text.count("исправлены сохранённые поля") == 1
    assert history(database) == [*initial[:-1], revised]


def test_failure_at_refresh_state_write_rolls_back_quotes_and_fact(
    seeded, release, caplog
):
    database, initial = seeded
    current_forecast(database, release)
    first_days = [
        quote(day, 100)
        for day in ("2026-11-30", "2026-12-01", "2026-12-02", "2026-12-03")
    ]
    assert deliver(database, initial[-1], *first_days).status == "iss"
    original_rows = history(database)
    original_log = forecast_log(database)
    original_state = refresh_state(database)
    with store(database) as db, db:
        db.execute("""
            CREATE TRIGGER reject_refresh BEFORE UPDATE ON refresh_state BEGIN
                SELECT CASE
                    WHEN (SELECT close FROM daily_prices WHERE trade_date='2026-12-03') != 102
                    OR NOT EXISTS (SELECT 1 FROM daily_prices WHERE trade_date='2026-12-04')
                    OR NOT EXISTS (SELECT 1 FROM forecasts
                        WHERE target_end='2026-12-04' AND actual_pct > 0)
                    THEN RAISE(ABORT, 'prices and facts must precede refresh state')
                END;
                SELECT RAISE(ABORT, 'simulated failure before commit');
            END
        """)
    revised = replace(first_days[-1], close=102)
    last = quote("2026-12-04", 100)
    with pytest.raises(sqlite3.IntegrityError, match="simulated failure before commit"):
        deliver(database, revised, last)
    assert history(database) == original_rows
    assert_frame_equal(forecast_log(database), original_log)
    assert refresh_state(database) == original_state
    assert "исправлены сохранённые поля" not in caplog.text

    with store(database) as db, db:
        db.execute("DROP TRIGGER reject_refresh")
    assert deliver(database, revised, last).status == "iss"
    assert history(database)[-2:] == [revised, last]
    assert forecast_log(database).iloc[0]["target_end"] == "2026-12-04"


@pytest.mark.parametrize(
    ("published", "target_start", "completed", "status"),
    [
        ("2026-11-29T20:59:59+00:00", "2026-11-30", True, "on_time"),
        ("2026-11-29T21:00:00+00:00", "2026-11-30", True, "unknown"),
        ("2026-11-30T15:00:00+00:00", "2026-11-30", True, "unknown"),
        ("2026-11-30T21:00:00+00:00", "2026-11-30", True, "late"),
        ("2026-12-05T12:00:00+00:00", "2026-11-30", True, "late"),
        ("2026-11-27T18:00:00+00:00", None, True, "unknown"),
        ("2026-11-27T18:00:00+00:00", "2026-11-30", False, "pending"),
    ],
)
def test_evaluate_publication_against_first_moscow_target_date(
    published, target_start, completed, status
):
    assert (
        forecast.publication_status(
            datetime.fromisoformat(published),
            date.fromisoformat(target_start) if target_start else None,
            completed=completed,
        )
        == status
    )


@pytest.mark.parametrize("scenario", ["complete", "gap", "partial_gap", "partial"])
def test_target_start_migration_on_existing_forecasts(seeded, release, scenario):
    database, initial = seeded
    current_forecast(database, release)
    closes = [
        quote(day, 100)
        for day in (
            "2026-11-30",
            "2026-12-01",
            "2026-12-02",
            "2026-12-03",
            "2026-12-04",
        )
    ]
    available = {
        "complete": closes,
        "gap": closes[1:],
        "partial_gap": closes[1:3],
        "partial": closes[:3],
    }
    relevant = available[scenario]
    assert deliver(database, initial[-1], *relevant).status == "iss"
    with store(database) as db, db:
        columns = {
            record["name"] for record in db.execute("PRAGMA table_info(forecasts)")
        }
        if "target_start" in columns:
            db.execute("ALTER TABLE forecasts DROP COLUMN target_start")
        if scenario != "complete":
            db.execute(
                "UPDATE forecasts SET completed=5, target_end='2026-12-04', actual_pct=0.0"
            )
    original = forecast_log(database)

    initialize(database)
    migrated = forecast_log(database)
    record = migrated.iloc[0]
    if "gap" in scenario:
        assert pd.isna(record["target_end"])
        assert pd.isna(record["target_start"])
        assert pd.isna(record["actual_pct"])
        assert record["completed"] == 0
    elif scenario == "complete":
        assert record["target_start"] == "2026-11-30"
        assert record["target_end"] == "2026-12-04" and record["actual_pct"] == 0
    else:
        assert pd.isna(record["target_start"])
        assert record["target_end"] == "2026-12-04" and record["actual_pct"] == 0
    immutable = original.columns.difference(["target_end", "actual_pct", "completed"])
    assert_frame_equal(original[immutable], migrated[immutable])
    initialize(database)
    assert_frame_equal(forecast_log(database), migrated)
    if scenario == "partial":
        assert deliver(database, *closes[2:]).added == 2
        recovered = forecast_log(database)
        assert recovered.iloc[0]["target_start"] == "2026-11-30"
        assert_frame_equal(original[immutable], recovered[immutable])


def test_closed_day_packet_cannot_overwrite_cache_or_journal(seeded, release):
    db, initial = seeded
    current_forecast(db, release)
    before = forecast_log(db)
    result = deliver(
        db, initial[-1], quote("2026-12-05", 100), quote("2026-12-07", 100)
    )
    assert result.status == "cache"
    assert history(db) == initial
    assert_frame_equal(before, forecast_log(db))


def test_complete_schedule_legacy_schema_and_rollback(tmp_path):
    rows = [quote("2026-12-05", 100)]
    db = seed_database(tmp_path, rows)
    with store(db) as conn, conn:
        conn.execute(
            "INSERT OR IGNORE INTO snapshot_state VALUES (1, ?)", ("2026-12-05",)
        )
        conn.execute("DROP TABLE IF EXISTS snapshot_schedule")
        conn.execute("DELETE FROM calendar_state")
    initialize(db, tmp_path / "snapshot.csv")
    assert history(db) == rows


def test_recheck_twenty_five_closes_revises_start(seeded, release):
    database, initial = seeded
    published = current_forecast(database, release)
    future = [
        quote(d, 100)
        for d in ("2026-11-30", "2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04")
    ]
    assert deliver(database, initial[-1], *future).status == "iss"
    revised = [*initial[:-1], replace(initial[-1], close=101), *future]
    starts = []

    def fetch(start, end, **options):
        starts.append(start)
        return [r for r in revised if start <= r.trade_date <= end]

    refresh_history(database, today=future[-1].trade_date, fetch=fetch)
    assert starts == [revised[-25].trade_date]
    row = forecast_log(database).iloc[0]
    assert row.prediction_pct == published.prediction_pct
    assert row.actual_pct == pytest.approx(100 / 101 / 5**0.5)
