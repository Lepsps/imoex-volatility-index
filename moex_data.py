"""MOEX ISS transport and validated daily IMOEX records."""

import csv
import json
import math
import ssl
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass, fields, replace
from datetime import date, timedelta
from http.client import HTTPException, IncompleteRead
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import urlopen

BASE = "https://iss.moex.com/iss/history/engines/stock/markets/index"
SERIES_CHANGE = date(2025, 9, 16)
DEFAULT_CA_FILE = Path(__file__).resolve().parent / "certs" / "moex-ca.pem"
PageReader = Callable[[str, dict], dict]


class HistoryError(ValueError):
    """The exchange response or daily history could not be verified."""


@dataclass(frozen=True)
class DailyPrice:
    trade_date: date
    board: str
    session: int
    source: str
    open: float | None
    high: float | None
    low: float | None
    close: float
    segment: int = 0


CSV_FIELDS = ("secid", *(field.name for field in fields(DailyPrice)))


def iss_reader(
    ca_file: Path | None = DEFAULT_CA_FILE, timeout: float = 8
) -> PageReader:
    """Create a transport with the system trust store and optional extra authorities."""
    context = ssl.create_default_context()
    if ca_file is not None:
        context.load_verify_locations(cafile=str(ca_file))

    def read(url: str, query: dict) -> dict:
        for attempt in range(2):
            try:
                with urlopen(
                    f"{url}?{urlencode(query)}", context=context, timeout=timeout
                ) as response:
                    return json.load(response)
            except HTTPError as error:
                if attempt or error.code not in {429, 500, 502, 503, 504}:
                    raise
            except (URLError, TimeoutError, IncompleteRead) as error:
                if attempt or isinstance(getattr(error, "reason", error), ssl.SSLError):
                    raise
            time.sleep(0.5)
        raise AssertionError("retry loop exited without a result")

    return read


def _table(payload: Mapping, name: str, required: set[str]) -> list[dict]:
    try:
        block = payload[name]
        columns, values = block["columns"], block["data"]
        if (
            not isinstance(columns, list)
            or not all(isinstance(column, str) for column in columns)
            or len(columns) != len(set(columns))
            or not required.issubset(columns)
            or not isinstance(values, list)
        ):
            raise ValueError("unexpected schema")
        return [
            dict(zip(columns, row, strict=True)) for row in values if _check_row(row)
        ]
    except (KeyError, ValueError, TypeError) as error:
        raise HistoryError(f"Некорректный блок ISS {name}: {error}") from error


def _check_row(row: object) -> bool:
    if not isinstance(row, list):
        raise TypeError("expected an array")
    return True


def _price(value: object) -> float | None:
    if value in (None, ""):
        return None
    if isinstance(value, bool):
        raise HistoryError("Булево значение в поле цены")
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise HistoryError(f"Некорректная цена: {value}")
    return result


def validate_daily_range(row: DailyPrice) -> None:
    if row.close is None:
        raise HistoryError(f"{row.trade_date}: нет закрытия")
    for price in (row.open, row.close):
        if price is not None and (
            (row.high is not None and price > row.high)
            or (row.low is not None and price < row.low)
        ):
            raise HistoryError(
                f"{row.trade_date}: цена за пределами дневного диапазона"
            )


def _parse_price(raw: Mapping, source: str, session: int) -> DailyPrice:
    try:
        trade_date = date.fromisoformat(raw["TRADEDATE"])
        board = raw["BOARDID"]
        if raw["SECID"] != "IMOEX" or not isinstance(board, str) or not board.strip():
            raise HistoryError(f"{trade_date}: неверный индекс или площадка")
        if str(raw["TRADINGSESSION"]) != str(session):
            raise HistoryError(f"{trade_date}: ожидалась сессия {session}")
        close = _price(raw["CLOSE"])
        opening, high, low = (_price(raw.get(key)) for key in ("OPEN", "HIGH", "LOW"))
        if close is None:
            raise HistoryError(f"{trade_date}: нет закрытия")
        row = DailyPrice(trade_date, board, session, source, opening, high, low, close)
        validate_daily_range(row)
        return row
    except HistoryError:
        raise
    except (ValueError, TypeError, KeyError, OverflowError) as error:
        raise HistoryError(f"Некорректная строка IMOEX: {error}") from error


def _pages(
    read_page: PageReader, url: str, start: date, end: date, session: int
) -> list[DailyPrice]:
    query = {
        "from": start.isoformat(),
        "till": end.isoformat(),
        "iss.meta": "off",
        "iss.only": "history,history.cursor",
        "start": 0,
    }
    result: list[DailyPrice] = []
    previous_dates: set[date] = set()
    expected_total = None
    while True:
        try:
            payload = read_page(url, query.copy())
        except (OSError, ValueError, HTTPException) as error:
            raise HistoryError(f"Не удалось получить историю ISS: {error}") from error
        rows = _table(
            payload,
            "history",
            {"SECID", "TRADEDATE", "BOARDID", "TRADINGSESSION", "CLOSE"},
        )
        page_dates = set()
        for row in rows:
            price = _parse_price(
                row, "iss_legacy" if session == 3 else "iss_main", session
            )
            if not start <= price.trade_date <= end:
                raise HistoryError(
                    f"{price.trade_date}: строка за пределами запрошенного периода"
                )
            if price.trade_date in previous_dates:
                raise HistoryError("ISS повторил записи на разных страницах")
            result.append(price)
            page_dates.add(price.trade_date)
        previous_dates.update(page_dates)

        if "history.cursor" not in payload:
            # A captured single-date response can lack a cursor. For a period
            # its absence prevents proving that all pages were returned.
            if start == end and query["start"] == 0:
                return result
            raise HistoryError("В ответе за период отсутствует history.cursor")
        cursor = _table(payload, "history.cursor", {"INDEX", "TOTAL", "PAGESIZE"})
        if not cursor and not rows and query["start"] == 0:
            return result
        if len(cursor) != 1:
            raise HistoryError("Ожидалась одна строка курсора ISS")
        index, total, size = (cursor[0][key] for key in ("INDEX", "TOTAL", "PAGESIZE"))
        if (
            any(type(value) is not int for value in (index, total, size))
            or not 0 <= index <= total
            or index != query["start"]
            or size <= 0
            or (expected_total is not None and total != expected_total)
            or len(rows) != min(size, total - index)
        ):
            raise HistoryError("Неполная страница или некорректный курсор ISS")
        expected_total = total
        if index + size >= total:
            return result
        query["start"] = index + size


DEFAULT_CALENDAR = Path(__file__).resolve().parent / "data/main_session_calendar.csv"


def read_main_session_calendar(path: Path = DEFAULT_CALENDAR) -> dict[date, bool]:
    """Return verified main-session flags keyed by calendar date."""
    with path.open(encoding="utf-8", newline="") as stream:
        return parse_main_session_calendar(stream)


def parse_main_session_calendar(stream: Iterable[str]) -> dict[date, bool]:
    days: dict[date, bool] = {}
    reader = csv.DictReader(stream)
    if reader.fieldnames != ["trade_date", "kind", "source"]:
        raise HistoryError("Неверные колонки календаря основных сессий")
    for number, row in enumerate(reader, 2):
        value = row["trade_date"]
        kind = row["kind"]
        source = row["source"] or ""
        try:
            url = urlsplit(source)
            day = date.fromisoformat(value or "")
            if (
                day.isoformat() != value
                or kind not in {"main_session", "no_main_session"}
                or url.scheme != "https"
                or url.netloc not in {"www.moex.com", "fs.moex.com"}
                or not url.path.strip("/")
                or any(character.isspace() for character in source)
                or day in days
                or None in row
            ):
                raise ValueError
        except ValueError as error:
            raise HistoryError(
                f"Некорректная запись календаря в строке {number}"
            ) from error
        days[day] = kind == "main_session"
    if not days:
        raise HistoryError("Пустой календарь основных сессий")
    return days


def calendar_coverage(calendar: Mapping[date, bool]) -> tuple[date, date]:
    """Return the latest span with an explicit entry for each calendar day."""
    last = max(calendar)
    first = last
    for day in sorted(calendar, reverse=True)[1:]:
        if (first - day).days != 1:
            break
        first = day
    return first, last


def normalize_history(
    rows: Iterable[DailyPrice],
    *,
    expected_sessions: Iterable[date] | None = None,
    breaks: Iterable[date] = (),
    closed_days: Iterable[date] = (),
    calendar: Mapping[date, bool] | None = None,
) -> list[DailyPrice]:
    """Deduplicate exact repeats and segment around unresolved gaps.

    Explicit breaks designate the first available session after a discontinuity.
    A supplied complete schedule takes precedence over partial calendar evidence.
    Unknown weekdays break continuity unless explicitly marked closed.
    """
    unique: dict[date, DailyPrice] = {}
    known_breaks = set(breaks)
    known_closed = set(closed_days)
    ordered = sorted(rows, key=lambda row: row.trade_date)
    for index, row in enumerate(ordered):
        if index and row.segment > ordered[index - 1].segment:
            known_breaks.add(row.trade_date)
        base = replace(row, segment=0)
        if row.trade_date in unique and unique[row.trade_date] != base:
            raise HistoryError(
                f"{row.trade_date}: конфликт строк официального закрытия"
            )
        unique[row.trade_date] = base

    verified = calendar or {}
    expected = (
        set(expected_sessions)
        if expected_sessions is not None
        else {day for day, main in verified.items() if main}
    )
    if expected_sessions is None:
        for day in unique:
            if verified.get(day) is False:
                raise HistoryError(f"{day}: закрытие в день без основной сессии")
    elif expected and (extra := unique.keys() - expected):
        raise HistoryError(f"{min(extra)}: дата отсутствует в полном расписании")
    missing = sorted(expected - unique.keys())
    result = []
    segment = 0
    missing_index = 0
    for row in unique.values():
        if result:
            previous = result[-1].trade_date
            while missing_index < len(missing) and missing[missing_index] <= previous:
                missing_index += 1
            calendar_gap = (
                missing_index < len(missing) and missing[missing_index] < row.trade_date
            )
            weekdays = (
                previous + timedelta(days=offset)
                for offset in range(1, (row.trade_date - previous).days)
            )
            unknown_gap = expected_sessions is None and any(
                day.weekday() < 5
                and day not in known_closed
                and verified.get(day, True)
                for day in weekdays
            )
            if row.trade_date in known_breaks or calendar_gap or unknown_gap:
                segment += 1
        result.append(replace(row, segment=segment))
    return result


def fetch_history(
    start: date,
    end: date,
    *,
    ca_file: Path | None = DEFAULT_CA_FILE,
    read_page: PageReader | None = None,
) -> list[DailyPrice]:
    if start > end:
        raise HistoryError("Начальная дата позже конечной")
    read = read_page if read_page is not None else iss_reader(ca_file)
    rows: list[DailyPrice] = []
    if start < SERIES_CHANGE:
        rows.extend(
            _pages(
                read,
                f"{BASE}/securities/IMOEX.json",
                start,
                min(end, date(2025, 9, 15)),
                3,
            )
        )
    if end >= SERIES_CHANGE:
        rows.extend(
            _pages(
                read,
                f"{BASE}/sessions/1/securities/IMOEX.json",
                max(start, SERIES_CHANGE),
                end,
                1,
            )
        )
    return normalize_history(rows, expected_sessions=())


def write_history(path: Path, rows: Iterable[DailyPrice]) -> None:
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows({"secid": "IMOEX", **asdict(row)} for row in rows)


def load_history(path: Path) -> list[DailyPrice]:
    """Read a normalized snapshot without filling prices or trading days."""
    result = []
    with path.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames != list(CSV_FIELDS):
            raise HistoryError(
                "Неверная схема CSV. Ожидается снимок download_history.py"
            )
        for line, row in enumerate(reader, start=2):
            try:
                day = date.fromisoformat(row["trade_date"])
                session = 3 if day < SERIES_CHANGE else 1
                raw = {
                    "TRADEDATE": row["trade_date"],
                    "BOARDID": row["board"],
                    "SECID": row["secid"],
                    "TRADINGSESSION": row["session"],
                    "OPEN": row["open"],
                    "HIGH": row["high"],
                    "LOW": row["low"],
                    "CLOSE": row["close"],
                }
                price = _parse_price(raw, row["source"], session)
                if not price.source:
                    raise HistoryError("Не указан источник строки")
                segment = int(row["segment"])
                if segment < 0 or (result and segment < result[-1].segment):
                    raise HistoryError("Участки истории должны идти по порядку")
                if result and day <= result[-1].trade_date:
                    raise HistoryError(
                        "Ожидаются уникальные даты в порядке возрастания"
                    )
                result.append(replace(price, segment=segment))
            except (ValueError, TypeError) as error:
                raise HistoryError(f"{path.name}, строка {line}: {error}") from error
    return normalize_history(result, expected_sessions=())
