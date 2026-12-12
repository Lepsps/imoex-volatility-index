"""Closing prices and five-session windows for the interactive report."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date as Day
from datetime import timedelta
from typing import Literal

from imoex.market.iss import DailyPrice
from imoex.ml.features import HORIZON, build_targets


@dataclass(frozen=True)
class Quote:
    date: Day
    open: float | None
    high: float | None
    low: float | None
    close: float
    previous: float | None
    sessions: list[Day]
    trailing: float | None
    change: float | None


@dataclass(frozen=True)
class Market:
    today: Day
    expected_date: Day | None
    freshness: Literal["current", "awaiting_close", "stale", "unknown"]
    prior_volatility: list[float]
    quotes: list[Quote]


def next_sessions(after: Day, calendar: Mapping[Day, bool]) -> list[Day]:
    """Only make a dated projection when the intervening schedule is known."""
    days = []
    cursor = after + timedelta(days=1)
    while len(days) < HORIZON:
        if cursor not in calendar:
            return []
        if calendar[cursor]:
            days.append(cursor)
        cursor += timedelta(days=1)
    return days


def market_snapshot(
    prices: Sequence[DailyPrice],
    today: Day,
    calendar: Mapping[Day, bool],
    since: Day,
) -> Market:
    latest = prices[-1].trade_date
    # Without a newly reported close the current session is still pending.
    expected = today
    if latest != today and calendar.get(today):
        expected -= timedelta(days=1)
    while calendar.get(expected) is False:
        expected -= timedelta(days=1)
    if today not in calendar or expected not in calendar or latest > today:
        expected = None
        status = "unknown"
    elif latest < expected:
        status = "stale"
    elif calendar[today] and latest < today:
        status = "awaiting_close"
    else:
        status = "current"

    upcoming = next_sessions(latest, calendar)
    actual = build_targets(prices)["target_pct"].to_numpy()
    prior = []
    quotes = []
    for i, row in enumerate(prices):
        trailing = None
        if i >= HORIZON and prices[i - HORIZON].segment == row.segment:
            trailing = float(actual[i - HORIZON])
        if row.trade_date < since and i < len(prices) - 1:
            if trailing is not None:
                prior.append(trailing)
            continue
        previous = (
            prices[i - 1].close if i and prices[i - 1].segment == row.segment else None
        )
        future = prices[i + 1 : i + HORIZON + 1]
        dates = [p.trade_date for p in future if p.segment == row.segment]
        change = None
        if len(dates) == HORIZON:
            change = 100 * (future[-1].close / row.close - 1)
        elif len(dates) == len(future) and upcoming:
            dates.extend(upcoming[: HORIZON - len(dates)])
        else:
            dates = []
        quotes.append(
            Quote(
                row.trade_date,
                row.open,
                row.high,
                row.low,
                row.close,
                previous,
                dates,
                trailing,
                change,
            )
        )
    return Market(today, expected, status, prior, quotes)
