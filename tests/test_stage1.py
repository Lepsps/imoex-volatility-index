import hashlib
import io
import json
import os
import sys
import unittest
from contextlib import redirect_stdout
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from imoex.market.download import main, read_snapshot, save_snapshot
from imoex.market.iss import HistoryError, fetch_history, normalize_history

FIXTURES = Path(__file__).parent / "fixtures"
JANUARY_START = date(2024, 1, 9)
JANUARY_END = date(2024, 1, 12)


def fixture(name):
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def page(columns, rows, *, index, total, size):
    return {
        "history": {"columns": columns, "data": rows},
        "history.cursor": {
            "columns": ["INDEX", "TOTAL", "PAGESIZE"],
            "data": [[index, total, size]],
        },
    }


class StageOneHistory(unittest.TestCase):
    def setUp(self):
        self.legacy = fixture("IMOEX.json")
        self.columns = self.legacy["history"]["columns"]
        self.raw_rows = self.legacy["history"]["data"]
        self.main_session = fixture("IMOEX-2026-11-27.json")

    def test_reads_both_pages_by_column_name_and_returns_sorted_history(self):
        responses = {
            0: page(self.columns, self.raw_rows[2:], index=0, total=4, size=2),
            2: page(
                self.columns[::-1],
                [row[::-1] for row in self.raw_rows[:2]],
                index=2,
                total=4,
                size=2,
            ),
        }
        requested = []

        def read(url, query):
            self.assertEqual(query["iss.only"], "history,history.cursor")
            requested.append(query["start"])
            return responses[query["start"]]

        rows = fetch_history(JANUARY_START, JANUARY_END, read_page=read)

        self.assertEqual(requested, [0, 2])
        self.assertEqual([row.trade_date.day for row in rows], [9, 10, 11, 12])
        self.assertEqual(
            [row.close for row in rows], [3155.55, 3164.7, 3181.25, 3185.22]
        )

    def test_rejects_repeated_and_truncated_pages(self):
        first = page(self.columns, self.raw_rows[:2], index=0, total=4, size=2)
        same_close = self.raw_rows[1].copy()
        session = self.columns.index("TRADINGSESSION")
        raw_session = same_close[session]
        same_close[session] = (
            int(raw_session) if isinstance(raw_session, str) else str(raw_session)
        )
        for description, second_rows, total in (
            ("partially repeated", self.raw_rows[1:3], 4),
            ("repeated session encoded differently", [same_close, self.raw_rows[2]], 4),
            ("prematurely empty", [], 4),
            ("prematurely short", self.raw_rows[2:3], 4),
            ("shrinking total", self.raw_rows[2:3], 3),
        ):
            with self.subTest(description=description):
                second = page(self.columns, second_rows, index=2, total=total, size=2)
                responses = {0: first, 2: second}
                with self.assertRaises(HistoryError):
                    fetch_history(
                        JANUARY_START,
                        JANUARY_END,
                        read_page=lambda url, query: responses[query["start"]],
                    )

    def test_switches_endpoint_and_session_at_publication_change(self):
        start, end = date(2025, 9, 15), date(2025, 9, 16)
        old_route = "/markets/index/securities/IMOEX.json"
        new_route = "/markets/index/sessions/1/securities/IMOEX.json"
        expected = {
            old_route: (start, self.legacy),
            new_route: (end, self.main_session),
        }
        requests = []

        def read(url, query):
            route = url[url.index("/markets/") :]
            day, sample = expected[route]
            requests.append(route)
            self.assertEqual((query["from"], query["till"]), (str(day), str(day)))
            history = sample["history"]
            row = history["data"][0].copy()
            row[history["columns"].index("TRADEDATE")] = str(day)
            return page(history["columns"], [row], index=0, total=1, size=100)

        rows = fetch_history(start, end, read_page=read)

        self.assertCountEqual(requests, [old_route, new_route])
        self.assertEqual(
            [(row.trade_date, row.session, row.source) for row in rows],
            [(start, 3, "iss_legacy"), (end, 1, "iss_main")],
        )
        self.assertEqual(
            (rows[1].open, rows[1].high, rows[1].low, rows[1].close),
            (2343.68, 2377.3, 2329.32, 2366.53),
        )

    def test_rejects_wrong_session_and_invalid_prices(self):
        for field, value in (
            ("TRADINGSESSION", "1"),
            ("CLOSE", None),
            ("HIGH", "NaN"),
            ("LOW", True),
            ("LOW", 0),
            ("OPEN", 4000),
        ):
            with self.subTest(field=field, value=value):
                row = self.raw_rows[0].copy()
                row[self.columns.index(field)] = value
                invalid = page(self.columns, [row], index=0, total=1, size=100)
                with self.assertRaises(HistoryError):
                    fetch_history(
                        JANUARY_START, JANUARY_START, read_page=lambda *args: invalid
                    )

    def test_identical_duplicates_collapse_and_conflicting_closes_fail(self):
        original = self.raw_rows[0]
        different = original.copy()
        different[self.columns.index("CLOSE")] = 3156.55
        for repeat in (original, different):
            with self.subTest(conflicting=repeat is different):
                payload = page(
                    self.columns, [original, repeat], index=0, total=2, size=2
                )
                if repeat is different:
                    with self.assertRaises(HistoryError):
                        fetch_history(
                            JANUARY_START,
                            JANUARY_START,
                            read_page=lambda *args: payload,
                        )
                else:
                    rows = fetch_history(
                        JANUARY_START, JANUARY_START, read_page=lambda *args: payload
                    )
                    self.assertEqual([row.close for row in rows], [3155.55])

    def test_calendar_distinguishes_missing_session_from_exchange_holiday(self):
        rows = fetch_history(
            JANUARY_START, JANUARY_END, read_page=lambda *args: self.legacy
        )
        observed = [rows[0], rows[2], rows[3]]
        missing = normalize_history(
            observed, expected_sessions=[row.trade_date for row in rows]
        )
        holiday = normalize_history(
            observed, expected_sessions=[row.trade_date for row in observed]
        )

        self.assertEqual([row.segment for row in missing], [0, 1, 1])
        self.assertEqual([row.segment for row in holiday], [0, 0, 0])
        self.assertEqual(
            [row.segment for row in normalize_history(observed)], [0, 1, 1]
        )

    def test_cli_produces_reproducible_csv_and_reports_missing_sessions(self):
        partial_ohlc = self.raw_rows[3].copy()
        partial_ohlc[self.columns.index("OPEN")] = None
        payload = page(
            self.columns,
            [self.raw_rows[0], self.raw_rows[2], partial_ohlc],
            index=0,
            total=3,
            size=100,
        )
        with TemporaryDirectory() as directory:
            path = Path(directory) / "imoex_daily.csv"
            calendar = Path(directory) / "sessions.txt"
            calendar.write_text(
                "2024-01-09\n2024-01-10\n2024-01-11\n2024-01-12\n", encoding="utf-8"
            )
            options = [
                "download_history.py",
                "--from",
                str(JANUARY_START),
                "--till",
                str(JANUARY_END),
                "--output",
                str(path),
                "--expected-sessions",
                str(calendar),
            ]
            with (
                patch.object(sys, "argv", options),
                patch(
                    "imoex.market.iss.iss_reader", return_value=lambda *args: payload
                ),
                redirect_stdout(io.StringIO()),
            ):
                main()
                first_csv = path.read_bytes()
                main()
            rows, metadata = read_snapshot(path)

            self.assertEqual(path.read_bytes(), first_csv)
            self.assertEqual([row.close for row in rows], [3155.55, 3181.25, 3185.22])
            self.assertIsNone(rows[-1].open)
            self.assertEqual([row.segment for row in rows], [0, 1, 1])
            self.assertEqual(metadata["calendar_missing"], ["2024-01-10"])
            self.assertEqual(metadata["segment_starts"], ["2024-01-11"])
            self.assertEqual(
                metadata["by_year"], {"2024": {"rows": 3, "complete_ohlc": 2}}
            )
            self.assertEqual(metadata["sha256"], hashlib.sha256(first_csv).hexdigest())

            path.write_bytes(first_csv.replace(b"3155.55", b"3155.56"))
            with self.assertRaisesRegex(HistoryError, "Контрольная сумма"):
                read_snapshot(path)

    def test_metadata_write_failure_preserves_existing_snapshot(self):
        rows = fetch_history(
            JANUARY_START, JANUARY_END, read_page=lambda *args: self.legacy
        )
        with TemporaryDirectory() as directory:
            path = Path(directory) / "imoex_daily.csv"
            save_snapshot(path, rows[:2], {})
            before = read_snapshot(path)
            replace_file = os.replace

            def fail_metadata_replace(source, destination):
                if Path(destination) == path.with_suffix(".meta.json"):
                    raise OSError("metadata write failed")
                replace_file(source, destination)

            with patch(
                "imoex.market.download.os.replace", side_effect=fail_metadata_replace
            ):
                with self.assertRaisesRegex(OSError, "metadata write failed"):
                    save_snapshot(path, rows, {})

            self.assertEqual(read_snapshot(path), before)

    def test_probe_exits_unsuccessfully_and_reports_later_intervals(self):
        def read(url, query):
            if query["from"] == "2015-01-01":
                raise OSError("test connection failure")
            if query["from"] == "2024-01-09":
                return self.legacy
            if query["from"] == "2026-11-27":
                return self.main_session
            return {
                "history": {"columns": self.columns, "data": []},
                "history.cursor": {
                    "columns": ["INDEX", "TOTAL", "PAGESIZE"],
                    "data": [],
                },
            }

        with (
            patch.object(sys, "argv", ["download_history.py", "--probe"]),
            patch("imoex.market.iss.iss_reader", return_value=read),
            redirect_stdout(io.StringIO()) as output,
        ):
            with self.assertRaises(SystemExit) as exit_status:
                main()

        self.assertEqual(exit_status.exception.code, 1)
        reports = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual(len(reports), 4)
        self.assertIn("test connection failure", reports[0]["error"])
        self.assertEqual(reports[-1]["closes"], {"2026-11-27": 2366.53})
