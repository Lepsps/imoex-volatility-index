"""Time-ordered splits and metrics in percentage points."""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from imoex.market.iss import DailyPrice
from imoex.ml.features import (
    CLOSE_FEATURES,
    HORIZON,
    build_features,
    build_supervised,
    build_targets,
    training_history,
)

VALIDATION_START = pd.Timestamp("2024-01-01")
TEST_START = pd.Timestamp("2025-01-01")
LEGACY_STRONG_THRESHOLD = 1.49025


@dataclass(frozen=True)
class DateSplit:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    before_test: pd.DataFrame


def history_coverage(rows: Sequence[DailyPrice]) -> pd.DataFrame:
    features = build_features(rows)
    targets = build_targets(rows)
    dates, ends = features["as_of_date"], targets["target_end"]
    lookback = features[CLOSE_FEATURES].notna().all(axis=1)
    known_target = targets[["target_end", "target_pct"]].notna().all(axis=1)
    usable = lookback & known_target
    train = usable & (ends < VALIDATION_START)
    validation = usable & (dates >= VALIDATION_START) & (ends < TEST_START)
    test = usable & (dates >= TEST_START)
    coverage = (
        pd.DataFrame(
            {
                "closes": True,
                "usable": usable,
                "short_lookback": ~lookback,
                "short_target": lookback & ~known_target,
                "train": train,
                "validation": validation,
                "test": test,
                "purged_boundary": usable & ~(train | validation | test),
            }
        )
        .groupby(dates.dt.year.rename("year"))
        .sum()
    )
    coverage["covered_pct"] = 100 * coverage["usable"] / coverage["closes"]
    return coverage


def split_by_time(
    frame: pd.DataFrame,
    validation_start: pd.Timestamp = VALIDATION_START,
    test_start: pd.Timestamp = TEST_START,
) -> DateSplit:
    dates = frame["as_of_date"]
    ends = frame["target_end"]
    if (
        dates.hasnans
        or ends.hasnans
        or dates.duplicated().any()
        or not dates.is_monotonic_increasing
        or (ends <= dates).any()
    ):
        raise ValueError(
            "Ожидаются уникальные даты и известный факт после даты прогноза"
        )
    if validation_start >= test_start:
        raise ValueError("Валидация должна предшествовать тесту")
    split = DateSplit(
        train=frame[ends < validation_start],
        validation=frame[(dates >= validation_start) & (ends < test_start)],
        test=frame[dates >= test_start],
        before_test=frame[ends < test_start],
    )
    if any(part.empty for part in (split.train, split.validation, split.test)):
        raise ValueError(
            "Недостаточно данных для разбиения: проверьте границы периодов"
        )
    return split


def validation_folds(
    split: DateSplit, count: int = 3
) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    """Expand training before contiguous validation blocks, purging unknown labels."""
    if not 1 <= count <= len(split.validation):
        raise ValueError("Недопустимое число блоков валидации")
    folds = []
    for positions in np.array_split(np.arange(len(split.validation)), count):
        block = split.validation.iloc[positions]
        history = split.before_test
        train = history[history["target_end"] < block["as_of_date"].iloc[0]]
        folds.append((train, block))
    return folds


def summarize_part(part: pd.DataFrame) -> dict:
    return {
        "rows": len(part),
        "first_forecast": part["as_of_date"].min().date().isoformat(),
        "last_forecast": part["as_of_date"].max().date().isoformat(),
        "last_fact": part["target_end"].max().date().isoformat(),
    }


def score_predictions(actual, predicted) -> dict:
    if isinstance(actual, pd.Series) and isinstance(predicted, pd.Series):
        if not actual.index.is_unique or not actual.index.equals(predicted.index):
            raise ValueError(
                "Даты фактов и прогнозов должны совпадать в заданном порядке"
            )
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if (
        actual.ndim != 1
        or actual.shape != predicted.shape
        or not actual.size
        or not np.isfinite(actual).all()
        or not np.isfinite(predicted).all()
    ):
        raise ValueError("Ожидаются непустые сопоставимые ряды факта и прогноза")
    difference = predicted - actual
    return {
        "rows": actual.size,
        "mae_pp": float(np.abs(difference).mean()),
        "bias_pp": float(difference.mean()),
        "rmse_pp": float(np.sqrt(np.square(difference).mean())),
    }


def holdout_slices(
    frame: pd.DataFrame,
    ordinals: Mapping[pd.Timestamp, int],
    strong_threshold: float,
) -> list[tuple[str, pd.DataFrame]]:
    slices = [
        (f"year_{year}", subset)
        for year, subset in frame.groupby(frame["as_of_date"].dt.year)
    ]
    strong = frame[frame["target_pct"] >= strong_threshold]
    if not strong.empty:
        slices.append(("strong", strong))
    stride = frame["as_of_date"].map(ordinals) % HORIZON
    slices.extend(
        (f"stride_{offset}", subset) for offset, subset in frame.groupby(stride)
    )
    return slices


def compare_holdouts(
    active: pd.DataFrame, candidate: pd.DataFrame, baseline: pd.Series
) -> tuple[pd.DataFrame, dict[str, int], bool]:
    shared = active.merge(
        candidate,
        on="as_of_date",
        suffixes=("_active", "_candidate"),
        validate="one_to_one",
    )
    same_window = shared["target_end_active"] == shared["target_end_candidate"]
    same_fact = np.isclose(
        shared["target_pct_active"], shared["target_pct_candidate"], rtol=0, atol=1e-12
    )
    aligned = shared[same_window & same_fact].copy()
    aligned["rms_20"] = aligned["as_of_date"].map(baseline)
    counts = {
        "shared_dates": len(shared),
        "changed_window": int((~same_window).sum()),
        "changed_fact": int((same_window & ~same_fact).sum()),
        "aligned": len(aligned),
        "candidate_only": len(candidate) - len(shared),
        "active_only": len(active) - len(shared),
    }
    strong = aligned[aligned["target_pct_active"] >= LEGACY_STRONG_THRESHOLD]
    metrics = pd.DataFrame(
        [
            {
                "slice": label,
                "method": method,
                **score_predictions(cohort["target_pct_active"], cohort[column]),
            }
            for label, cohort in (("all", aligned), ("strong", strong))
            if not cohort.empty
            for method, column in (
                ("active", "prediction_pct_active"),
                ("candidate", "prediction_pct_candidate"),
                ("rms_20", "rms_20"),
            )
        ]
    )
    if strong.empty:
        return metrics, counts, False
    scores = metrics.pivot(index="slice", columns="method", values="mae_pp")
    return metrics, counts, bool(scores["candidate"].le(scores["active"]).all())


def main() -> None:
    rows, _ = training_history()
    split = split_by_time(build_supervised(rows))
    info = {
        name: summarize_part(getattr(split, name))
        for name in ("train", "validation", "test")
    }
    info["folds"] = [
        {"train": summarize_part(train), "validation": summarize_part(validation)}
        for train, validation in validation_folds(split)
    ]
    info["coverage_by_year"] = history_coverage(rows).to_dict(orient="index")
    print(json.dumps(info, ensure_ascii=False, indent=2))


def direction_coverage(rows, features, targets):
    """Provide date-level audit trails; never reveal holdout classes during selection."""
    from imoex.ml.features import DIRECTION_GROUPS

    dates = features.as_of_date
    end = targets.target_end
    usable_before_test = end < TEST_START
    all_dates, totals = [], []
    sizes = {k: 20 for k in DIRECTION_GROUPS}
    sizes.update(volatility=22, all=22)
    segment = pd.Series([r.segment for r in rows], index=dates.index)
    position = segment.groupby(segment).cumcount()
    for name, length in sizes.items():
        cols = direction_columns(name)
        valid = features[cols].notna().all(axis=1)
        cross = ((dates < VALIDATION_START) & (end >= VALIDATION_START)) | (
            (dates < TEST_START) & (end >= TEST_START)
        )
        reason = np.select(
            [
                dates.index < length,
                position < length,
                ~valid,
                dates.index >= len(rows) - HORIZON,
                end.isna(),
                cross,
            ],
            ["lookback", "gap", "missing_features", "unfinished", "gap", "boundary"],
            default="eligible",
        )
        audit = targets[["as_of_date", "target_start", "target_end"]].assign(
            group=name, reason=reason, segment=segment
        )
        all_dates.append(audit)
        for year, block in audit.groupby(dates.dt.year):
            eligible = block.index[block.reason == "eligible"]
            part = targets.loc[eligible]
            record = dict(
                group=name,
                year=year,
                closes=len(block),
                usable=len(part),
                coverage=len(part) / len(block),
                **block.reason.value_counts().to_dict(),
            )
            if year < TEST_START.year:
                assert usable_before_test.loc[eligible].all()
                for sign in ("up", "down", "flat"):
                    record[sign] = int((part.direction == sign).sum())
                for field in part.filter(regex="^(up|down)_"):
                    record[field] = part[field].mean() if len(part) else None
            totals.append(record)
    return pd.concat(all_dates, ignore_index=True), pd.DataFrame(totals)


def direction_columns(group):
    from imoex.ml.features import DIRECTION_GROUPS

    groups = (
        list(DIRECTION_GROUPS)
        if group == "all"
        else list(dict.fromkeys(["short", group]))
    )
    return [col for g in groups for col in DIRECTION_GROUPS[g]]


def feature_audit(frame):
    from imoex.ml.features import DIRECTION_GROUPS

    reasons = {
        "short": "Базовый знак и накопленное изменение",
        "trend": "Проверка продолжения тренда",
        "momentum": "Серии и относительная сила",
        "volatility": "Изменение масштаба колебаний",
        "ohlc": "Положение цены внутри дня и разрыв открытия",
        "regime": "Удалённость от недавних экстремумов",
    }
    return pd.DataFrame(
        [
            dict(
                group=g,
                feature=f,
                missing=int(frame[f].isna().sum()),
                reason=reasons[g],
            )
            for g, cols in DIRECTION_GROUPS.items()
            for f in cols
        ]
    )


if __name__ == "__main__":
    main()
