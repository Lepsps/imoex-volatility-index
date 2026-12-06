"""Causal features and realised volatility on daily close-to-close returns."""

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import date
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd

from download_history import read_snapshot
from moex_data import (
    DEFAULT_CALENDAR,
    DailyPrice,
    normalize_history,
    read_main_session_calendar,
)

HORIZON = 5
CLOSE_FEATURES = ["abs_return_1", "rms_5", "rms_20", "rms_22"]
OHLC_FEATURES = [*CLOSE_FEATURES, "range_pct", "gap_pct"]
HAR_FEATURES = ["abs_return_1", "rms_5", "rms_22"]
DEFAULT_SNAPSHOT = Path(__file__).resolve().parent / "data" / "imoex_daily.csv"
DEFAULT_CLOSURES = DEFAULT_CALENDAR


def snapshot_breaks(rows: Sequence[DailyPrice], metadata: dict) -> set[date]:
    manual = metadata.get("manual_breaks")
    if isinstance(manual, list) and any(not isinstance(day, str) for day in manual):
        raise ValueError("Некорректная дата ручного разрыва в метаданных снимка")
    breaks = (
        {date.fromisoformat(day) for day in manual}
        if isinstance(manual, list)
        else set()
    )
    if metadata.get("expected_calendar_supplied") or not isinstance(manual, list):
        breaks.update(b.trade_date for a, b in pairwise(rows) if b.segment != a.segment)
    return breaks


def resegment_history(
    rows: Sequence[DailyPrice], calendar: Mapping[date, bool], breaks: set[date]
) -> list[DailyPrice]:
    return normalize_history(
        (replace(row, segment=0) for row in rows), breaks=breaks, calendar=calendar
    )


def training_history(
    path: Path = DEFAULT_SNAPSHOT, *, calendar: Mapping[date, bool] | None = None
) -> tuple[list[DailyPrice], dict]:
    """Keep the original ISS snapshot and apply separately documented calendar evidence."""
    rows, metadata = read_snapshot(path)
    return normalize_snapshot_history(rows, metadata, calendar=calendar), metadata


def normalize_snapshot_history(
    rows: list[DailyPrice],
    metadata: dict,
    *,
    calendar: Mapping[date, bool] | None = None,
) -> list[DailyPrice]:
    if metadata.get("expected_calendar_supplied"):
        return rows
    if calendar is None:
        calendar = read_main_session_calendar()
    return resegment_history(rows, calendar, snapshot_breaks(rows, metadata))


def _observations(rows: Sequence[DailyPrice]) -> tuple[pd.DataFrame, pd.Series]:
    frame = pd.DataFrame(
        {
            "as_of_date": pd.to_datetime([row.trade_date for row in rows]),
            "segment": [row.segment for row in rows],
            "close": np.asarray([row.close for row in rows], dtype=float),
            "open": np.asarray([row.open for row in rows], dtype=float),
            "high": np.asarray([row.high for row in rows], dtype=float),
            "low": np.asarray([row.low for row in rows], dtype=float),
        }
    )
    if (
        not frame["as_of_date"].is_monotonic_increasing
        or frame["as_of_date"].duplicated().any()
    ):
        raise ValueError("Нужны уникальные закрытия в порядке торговых дат")
    if not frame["segment"].is_monotonic_increasing:
        raise ValueError("Участки истории должны идти по порядку")
    previous = frame.groupby("segment", sort=False)["close"].shift()
    return frame, previous


def _rms(returns: pd.Series, by_segment: pd.Series, size: int) -> pd.Series:
    squared_mean = (
        returns.pow(2)
        .groupby(by_segment, sort=False)
        .transform(lambda group: group.rolling(size, min_periods=size).mean())
    )
    return np.sqrt(squared_mean)


def build_features(rows: Sequence[DailyPrice]) -> pd.DataFrame:
    frame, previous = _observations(rows)
    returns = 100 * (frame["close"] / previous - 1)
    result = frame[["as_of_date"]].copy()
    result["abs_return_1"] = returns.abs()
    for size in (5, 20, 22):
        result[f"rms_{size}"] = _rms(returns, frame["segment"], size)
    result["range_pct"] = 100 * (frame["high"] - frame["low"]) / previous
    result["gap_pct"] = 100 * (frame["open"] / previous - 1)
    return result


def ewma_20(rows: Sequence[DailyPrice]) -> pd.Series:
    """Past squared close returns with fixed span and independent segment histories."""
    frame, previous = _observations(rows)
    squared = (100 * (frame["close"] / previous - 1)).pow(2)
    smoothed = squared.groupby(frame["segment"], sort=False).transform(
        lambda segment: segment.ewm(span=20, adjust=False).mean()
    )
    return pd.Series(
        np.sqrt(smoothed.to_numpy()), index=frame["as_of_date"], name="ewma_20"
    )


def build_targets(rows: Sequence[DailyPrice]) -> pd.DataFrame:
    frame, previous = _observations(rows)
    returns = 100 * (frame["close"] / previous - 1)
    history_rms = _rms(returns, frame["segment"], HORIZON)
    return pd.DataFrame(
        {
            "as_of_date": frame["as_of_date"],
            "target_end": frame.groupby("segment", sort=False)["as_of_date"].shift(
                -HORIZON
            ),
            "target_pct": history_rms.groupby(frame["segment"], sort=False).shift(
                -HORIZON
            ),
        }
    )


def build_supervised(rows: Sequence[DailyPrice]) -> pd.DataFrame:
    return (
        build_features(rows)
        .merge(build_targets(rows), on="as_of_date", validate="one_to_one")
        .dropna(subset=[*CLOSE_FEATURES, "target_end", "target_pct"])
        .reset_index(drop=True)
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT)
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_SNAPSHOT.with_name("imoex_supervised.csv"),
    )
    args = parser.parse_args()
    rows, _ = training_history(args.snapshot)
    table = build_supervised(rows)
    if table.empty:
        parser.exit(1, "В снимке недостаточно непрерывных закрытий для обучения.\n")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)
    print(f"Сохранено {len(table)} примеров в {args.output}")


if __name__ == "__main__":
    main()
