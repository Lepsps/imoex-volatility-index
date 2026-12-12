import csv
import json
import unittest
from datetime import date, timedelta
from pathlib import Path

import pytest

from imoex.market.iss import (
    DailyPrice,
    HistoryError,
    fetch_history,
    normalize_history,
    read_main_session_calendar,
)


class HistoryContract(unittest.TestCase):
    def test_saved_close(self):
        payload = json.loads(
            (Path(__file__).parent / "fixtures" / "IMOEX-2026-11-27.json").read_text()
        )
        day = date(2026, 11, 27)
        rows = fetch_history(day, day, read_page=lambda url, query: payload)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].trade_date, day)
        self.assertEqual(rows[0].close, 2366.53)


def test_calendar_covers_the_turn_of_the_year():
    calendar = Path(__file__).resolve().parents[1] / "data/main_session_calendar.csv"
    with calendar.open() as stream:
        records = {row["trade_date"]: row for row in csv.DictReader(stream)}
    day = date(2026, 12, 1)
    while day <= date(2027, 1, 31):
        assert records[day.isoformat()]["source"].startswith("https://")
        day += timedelta(days=1)
    assert records["2026-12-31"]["kind"] == "no_main_session"
    assert records["2027-01-04"]["kind"] == "main_session"
    assert records["2027-01-07"]["kind"] == "no_main_session"


@pytest.mark.parametrize(
    "row",
    [
        "2027-02-30,main_session,https://www.moex.com/calendar",
        "2027-01-02,no_main_session,",
        "2027-01-02,no_main_session,https://www.moex.com/",
        "2027-01-01,main_session,https://www.moex.com/calendar",
    ],
)
def test_calendar_rejects_invalid_records(tmp_path, row):
    file = tmp_path / "calendar.csv"
    file.write_text(
        "trade_date,kind,source\n2027-01-01,no_main_session,https://www.moex.com/calendar\n"
        + row
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(HistoryError, match="строке 3"):
        read_main_session_calendar(file)


def test_calendar_distinguishes_holiday_from_missing_main_session(tmp_path):
    file = tmp_path / "calendar.csv"
    file.write_text(
        "trade_date,kind,source\n"
        "2026-11-28,main_session,https://www.moex.com/calendar\n"
        "2026-12-01,no_main_session,https://www.moex.com/calendar\n",
        encoding="utf-8",
    )
    days = [date(2026, 11, 27), date(2026, 11, 30), date(2026, 12, 2)]
    rows = [
        DailyPrice(day, "SNDX", 1, "iss_main", None, None, None, 100.0) for day in days
    ]
    calendar = read_main_session_calendar(file)
    assert [row.segment for row in normalize_history(rows, calendar=calendar)] == [
        0,
        1,
        1,
    ]
    assert [
        row.segment
        for row in normalize_history(rows, calendar=calendar, breaks=[days[-1]])
    ] == [0, 1, 2]
    assert [
        row.segment
        for row in normalize_history(rows, calendar=calendar, expected_sessions=days)
    ] == [0, 0, 0]


def test_official_closure_rejects_price_unless_complete_schedule_supersedes_it():
    day = date(2026, 12, 5)
    row = DailyPrice(day, "SNDX", 1, "iss_main", None, None, None, 100)
    calendar = read_main_session_calendar()
    with pytest.raises(HistoryError, match="2026-12-05"):
        normalize_history([row], calendar=calendar)
    assert normalize_history([row], expected_sessions=[day], calendar=calendar) == [row]


def test_calendar_covers_next_year_without_weekend_session_as_close():
    days = read_main_session_calendar()
    start, end = date(2026, 11, 30), date(2027, 12, 31)
    assert all(start + timedelta(days=i) in days for i in range((end - start).days + 1))
    assert days[date(2027, 2, 22)]
    assert not days[date(2027, 2, 23)]
    assert not days[date(2027, 12, 31)]


def test_complete_schedule_rejects_extra_close():
    row = DailyPrice(date(2026, 12, 5), "SNDX", 1, "iss_main", None, None, None, 100)
    with pytest.raises(HistoryError, match="2026-12-05"):
        normalize_history(
            [row], expected_sessions=[date(2026, 12, 4), date(2026, 12, 7)]
        )


def test_working_saturdays_anchor_windows():
    days = read_main_session_calendar()
    for iso in (
        "2018-04-28",
        "2018-06-09",
        "2018-12-29",
        "2024-04-27",
        "2024-11-02",
        "2024-12-28",
        "2027-02-20",
    ):
        assert days.get(date.fromisoformat(iso))
    rows = [
        DailyPrice(date(2027, 2, d), "SNDX", 1, "iss_main", None, None, None, 100)
        for d in (19, 20, 22)
    ]
    assert normalize_history(rows, calendar=days) == rows
    assert normalize_history(rows[::2], calendar=days)[-1].segment == 1
