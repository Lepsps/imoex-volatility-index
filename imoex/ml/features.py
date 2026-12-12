"""Causal features and realised volatility on daily close-to-close returns."""

import argparse
import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import date
from decimal import Decimal
from io import StringIO
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd

from imoex import ROOT
from imoex.market.download import read_snapshot
from imoex.market.iss import (
    DEFAULT_CALENDAR,
    DailyPrice,
    normalize_history,
    parse_main_session_calendar,
    read_main_session_calendar,
)

HORIZON = 5
CLOSE_FEATURES = ["abs_return_1", "rms_5", "rms_20", "rms_22"]
OHLC_FEATURES = [*CLOSE_FEATURES, "range_pct", "gap_pct"]
HAR_FEATURES = ["abs_return_1", "rms_5", "rms_22"]
DEFAULT_SNAPSHOT = ROOT / "data" / "imoex_daily.csv"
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


def _window(frame: pd.DataFrame) -> pd.DataFrame:
    dates = frame.groupby("segment", sort=False)["as_of_date"]
    return pd.DataFrame(
        {
            "as_of_date": frame.as_of_date,
            "target_start": dates.shift(-1),
            "target_end": dates.shift(-HORIZON),
        }
    )


def build_direction_targets(
    rows: Sequence[DailyPrice], thresholds=(1, 2)
) -> pd.DataFrame:
    frame, _ = _observations(rows)
    out = _window(frame)
    ends = frame.groupby("segment", sort=False).close.shift(-HORIZON)
    valid = ends.notna()
    # Compare in original price units, before conversion to a floating percentage.
    start = frame.close[valid].map(lambda v: Decimal(str(v)))
    delta = (ends[valid].map(lambda v: Decimal(str(v))) - start) * 100
    out["target_return_pct"] = (delta / start).astype(float)
    out["direction"] = delta.map(
        lambda d: "up" if d > 0 else "down" if d < 0 else "flat"
    )
    for x in thresholds:
        level = Decimal(str(x))
        if not level.is_finite() or level <= 0:
            raise ValueError("Порог должен быть положительным")
        key = format(level.normalize(), "f")
        if "up_" + key in out:
            raise ValueError("Повтор порога")
        out[f"up_{key}"] = (delta >= start * level).astype("boolean")
        out[f"down_{key}"] = (delta <= -start * level).astype("boolean")
    return out


def build_targets(rows: Sequence[DailyPrice]) -> pd.DataFrame:
    frame, previous = _observations(rows)
    returns = 100 * (frame["close"] / previous - 1)
    history_rms = _rms(returns, frame["segment"], HORIZON)
    return pd.DataFrame(
        {
            "as_of_date": frame["as_of_date"],
            "target_end": _window(frame)["target_end"],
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


DIRECTION_GROUPS = {
    "short": ["return_1_pct", "return_5_pct", "return_20_pct"],
    "trend": ["return_3_pct", "return_10_pct", "mean_gap_5", "mean_gap_20", "slope_20"],
    "momentum": ["rsi_14", "roc_12", "run"],
    "volatility": ["rms_5", "rms_20", "rms_22", "ewma_20", "rms_ratio"],
    "ohlc": ["range_pct", "gap_pct", "body_pct", "close_position"],
    "regime": ["drawdown_20", "above_min_20"],
}


def build_direction_features(rows: Sequence[DailyPrice]) -> pd.DataFrame:
    frame, previous = _observations(rows)
    out = build_features(rows).drop(columns="abs_return_1")
    close, segment = frame.close, frame.segment
    by = close.groupby(segment, sort=False)
    for lag in (1, 3, 5, 10, 12, 20):
        name = "roc_12" if lag == 12 else f"return_{lag}_pct"
        out[name] = 100 * (close / by.shift(lag) - 1)
    for length in (5, 20):
        avg = by.transform(lambda s: s.rolling(length).mean())
        out[f"mean_gap_{length}"] = 100 * (close / avg - 1)
    x = np.arange(20) - 9.5
    out["slope_20"] = (
        by.transform(lambda s: s.rolling(20).apply(lambda v: x @ v, raw=True))
        * 100
        / ((x @ x) * close)
    )
    move = close - previous
    gains = move.clip(lower=0).groupby(segment).transform(lambda s: s.rolling(14).sum())
    width = move.abs().groupby(segment).transform(lambda s: s.rolling(14).sum())
    out["rsi_14"] = (100 * gains / width.mask(width == 0)).mask(width == 0, 50)
    sign = np.sign(move)
    out["run"] = sign * (sign.groupby(sign.ne(sign.shift()).cumsum()).cumcount() + 1)
    out["ewma_20"] = ewma_20(rows).to_numpy()
    out["rms_ratio"] = (out.rms_5 / out.rms_20.mask(out.rms_20 == 0)).mask(
        out.rms_20 == 0, 1
    )
    out["body_pct"] = 100 * (close - frame.open) / previous
    span = frame.high - frame.low
    out["close_position"] = ((close - frame.low) / span.mask(span == 0)).mask(
        span == 0, 0.5
    )
    out["drawdown_20"] = 100 * (close / by.transform(lambda s: s.rolling(20).max()) - 1)
    out["above_min_20"] = 100 * (
        close / by.transform(lambda s: s.rolling(20).min()) - 1
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT)
    parser.add_argument("--calendar", type=Path, default=DEFAULT_CALENDAR)
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_SNAPSHOT.with_name("imoex_supervised.csv"),
    )
    args = parser.parse_args()
    original, source = read_snapshot(args.snapshot)
    calendar = digest = None
    if not source.get("expected_calendar_supplied"):
        data = args.calendar.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        calendar = parse_main_session_calendar(StringIO(data.decode("utf8")))
    rows = normalize_snapshot_history(original, source, calendar=calendar)
    table = build_supervised(rows)
    if table.empty:
        parser.exit(1, "В снимке недостаточно непрерывных закрытий для обучения.\n")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)
    hashes = {
        "source_sha256": source["sha256"],
        "calendar_sha256": digest,
        "schema_sha256": hashlib.sha256(
            json.dumps(list(table.columns)).encode()
        ).hexdigest(),
        "csv_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "rows": len(table),
    }
    args.output.with_suffix(".meta.json").write_text(
        json.dumps(hashes, indent=2) + "\n"
    )
    print(f"Сохранено {len(table)} примеров в {args.output}")


if __name__ == "__main__":
    main()
