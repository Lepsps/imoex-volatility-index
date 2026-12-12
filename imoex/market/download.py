"""Download a repeatable snapshot of official IMOEX daily history."""

import argparse
import fcntl
import hashlib
import itertools
import json
import os
import tempfile
from collections import Counter
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from imoex import ROOT
from imoex.market.iss import (
    DEFAULT_CA_FILE,
    DEFAULT_CALENDAR,
    SERIES_CHANGE,
    DailyPrice,
    HistoryError,
    fetch_history,
    load_history,
    normalize_history,
    read_main_session_calendar,
    write_history,
)

PROBES = (
    (date(2015, 1, 1), date(2015, 1, 20)),
    (date(2024, 1, 9), date(2024, 1, 12)),
    (date(2025, 9, 11), date(2025, 9, 19)),
    (date(2026, 11, 27), date(2026, 11, 27)),
)


def coverage(rows: list[DailyPrice]) -> dict:
    years = Counter(str(row.trade_date.year) for row in rows)
    complete = Counter(
        str(row.trade_date.year)
        for row in rows
        if None not in (row.open, row.high, row.low)
    )
    segment_starts = [
        row.trade_date.isoformat()
        for prev, row in itertools.pairwise(rows)
        if row.segment != prev.segment
    ]
    date_jumps = [
        {"after": prev.trade_date.isoformat(), "before": row.trade_date.isoformat()}
        for prev, row in itertools.pairwise(rows)
        if (row.trade_date - prev.trade_date) > timedelta(days=1)
    ]
    return {
        "rows": len(rows),
        "first": rows[0].trade_date.isoformat() if rows else None,
        "last": rows[-1].trade_date.isoformat() if rows else None,
        "boards": sorted({row.board for row in rows}),
        "sessions": sorted({row.session for row in rows}),
        "by_year": {
            year: {"rows": count, "complete_ohlc": complete[year]}
            for year, count in years.items()
        },
        "segment_starts": segment_starts,
        "calendar_date_jumps": date_jumps,
    }


def save_snapshot(path: Path, rows: list[DailyPrice], details: dict) -> None:
    if not rows:
        raise HistoryError("За выбранный период закрытий нет. Снимок не изменён.")
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata = path.with_suffix(".meta.json")
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        pending = Path(tmp) / "snapshot.csv"
        write_history(pending, rows)
        report = {
            **coverage(rows),
            **details,
            "downloaded_at_utc": datetime.now(UTC).isoformat(),
            "sha256": hashlib.sha256(pending.read_bytes()).hexdigest(),
            "session_change": SERIES_CHANGE.isoformat(),
        }
        pending_metadata = Path(tmp) / "snapshot.json"
        pending_metadata.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        with path.with_suffix(".lock").open("a", encoding="utf-8") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            backup = Path(tmp) / "previous.csv"
            if path.exists():
                os.link(path, backup)
            os.replace(pending, path)
            try:
                os.replace(pending_metadata, metadata)
            except OSError:
                if backup.exists():
                    os.replace(backup, path)
                else:
                    path.unlink()
                raise


def read_snapshot(path: Path) -> tuple[list[DailyPrice], dict]:
    """Read and verify the CSV and metadata from one published snapshot."""
    with path.with_suffix(".lock").open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        metadata = json.loads(
            path.with_suffix(".meta.json").read_text(encoding="utf-8")
        )
        checksum = hashlib.sha256(path.read_bytes()).hexdigest()
        if not isinstance(metadata, dict) or metadata.get("sha256") != checksum:
            raise HistoryError("Контрольная сумма CSV не совпадает с метаданными")
        return load_history(path), metadata


def _dates(path: Path | None) -> list[date]:
    return (
        [
            date.fromisoformat(line.strip())
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if path is not None
        else []
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from", dest="start", type=date.fromisoformat)
    parser.add_argument("--till", dest="end", type=date.fromisoformat)
    parser.add_argument("--ca-file", type=Path, default=DEFAULT_CA_FILE)
    parser.add_argument("--calendar", type=Path, default=DEFAULT_CALENDAR)
    parser.add_argument("--output", type=Path, default=ROOT / "data/imoex_daily.csv")
    parser.add_argument(
        "--expected-sessions",
        type=Path,
        help="Официальные даты торгов, по одной в строке",
    )
    parser.add_argument(
        "--breaks",
        type=Path,
        help="Даты начала новых участков после подтверждённых пропусков",
    )
    parser.add_argument(
        "--probe", action="store_true", help="Проверить четыре контрольных интервала"
    )
    args = parser.parse_args()
    try:
        if args.probe:
            failed = False
            for start, end in PROBES:
                try:
                    rows = fetch_history(start, end, ca_file=args.ca_file)
                    print(
                        json.dumps(
                            {
                                "from": str(start),
                                "till": str(end),
                                **coverage(rows),
                                "closes": {
                                    str(row.trade_date): row.close for row in rows
                                },
                            },
                            ensure_ascii=False,
                        )
                    )
                except (OSError, HistoryError) as error:
                    failed = True
                    print(
                        json.dumps(
                            {"from": str(start), "till": str(end), "error": str(error)},
                            ensure_ascii=False,
                        )
                    )
            if failed:
                parser.exit(1)
            return
        if args.start is None or args.end is None:
            parser.error("Для выгрузки укажи --from и --till")
        expected_dates = [
            day
            for day in _dates(args.expected_sessions)
            if args.start <= day <= args.end
        ]
        expected = None if args.expected_sessions is None else expected_dates
        if expected == []:
            raise HistoryError("В календаре нет торговых дат в указанном периоде")
        rows = fetch_history(args.start, args.end, ca_file=args.ca_file)
        breaks = _dates(args.breaks)
        rows = normalize_history(
            rows,
            expected_sessions=expected,
            breaks=breaks,
            calendar=read_main_session_calendar(args.calendar)
            if expected is None
            else None,
        )
        save_snapshot(
            args.output,
            rows,
            {
                "requested_from": str(args.start),
                "requested_till": str(args.end),
                "expected_calendar_supplied": args.expected_sessions is not None,
                "calendar_missing": sorted(
                    str(day)
                    for day in set(expected_dates) - {row.trade_date for row in rows}
                ),
                "manual_breaks": [str(day) for day in breaks],
            },
        )
        print(f"Сохранено {len(rows)} закрытий в {args.output}")
    except (OSError, ValueError) as error:
        parser.exit(1, f"Выгрузка остановлена: {error}\n")


if __name__ == "__main__":
    main()
