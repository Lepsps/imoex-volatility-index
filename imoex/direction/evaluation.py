"""Predeclared temporal protocol and probability scoring for five-session events."""

import numpy as np
import pandas as pd

from imoex.ml.evaluation import TEST_START, VALIDATION_START
from imoex.ml.features import HORIZON

CUTOFF = pd.Timestamp("2026-11-27")
CLASSES = ("up", "down", "flat")
EVENTS = ("up", "down", "up_1", "down_1", "up_2", "down_2")
EPS = 1e-15
EDGES = (0, 0.30, 0.40, 0.45, 0.55, 0.60, 0.70, 1)
PROTOCOL = dict(
    version=1,
    validation=str(VALIDATION_START.date()),
    test=str(TEST_START.date()),
    cutoff=str(CUTOFF.date()),
    thresholds=[1, 2],
    edges=EDGES,
    seed=42,
    blocks=[5, 10, 20],
    repeats=2000,
    confidence=0.95,
    required=60,
    approval="first 60 mature on_time shadow dates after freeze, ordered by as_of_date",
    orientation="model minus validation-selected reference",
    horizon=HORIZON,
    primary="up_log_loss",
    tie=0.001,
    secondary=["up_brier", "worst_fold", "calibration_error", "logistic"],
    thresholds_gate="both slices lower log loss and Brier no worse; reject systematic overconfidence",
    min_sigmoid=100,
    min_class=20,
    min_isotonic=1000,
    folds=3,
    clip=EPS,
    rare=20,
    flat="(n_flat+0.5)/(n_non_up+1)",
    missing="complete cases, common dates, no imputation",
    baselines=["expanding", "last252", "momentum_sign"],
    windows="target_end < first control date",
)


def blocks(history, control, count=3):
    if (
        len(control) < count
        or not control.as_of_date.is_monotonic_increasing
        or control.as_of_date.duplicated().any()
    ):
        raise ValueError("Недостаточно уникальных упорядоченных дат")
    from imoex.ml.evaluation import DateSplit, validation_folds

    split = DateSplit(history, control, control.iloc[:0], history)
    for past, block in validation_folds(split, count):
        if past.empty:
            raise ValueError("Нет завершённых окон до проверки")
        yield past, block


def calibration_blocks(past):
    # The first quarter is the initial fit. Each later quarter gets fresh OOF predictions.
    return blocks(past, past.iloc[max(6, len(past) // 4) :])


def can_calibrate(method, y):
    if method == "isotonic":
        return len(y) >= PROTOCOL["min_isotonic"] and len(np.unique(y)) == 2
    return (
        len(y) >= PROTOCOL["min_sigmoid"]
        and min(sum(y), len(y) - sum(y)) >= PROTOCOL["min_class"]
    )


def require_aligned(a, b):
    if a.empty or any(
        d.as_of_date.duplicated().any() or not d.as_of_date.is_monotonic_increasing
        for d in (a, b)
    ):
        raise ValueError("Пустые или повторные даты")
    if (
        len(a) == len(b)
        and all(
            np.array_equal(a[k].to_numpy(), b[k].to_numpy())
            for k in (
                "as_of_date",
                "target_start",
                "target_end",
                "target_return_pct",
                "direction",
            )
        )
        and all(
            np.array_equal(event_values(a, k), event_values(b, k)) for k in EVENTS[2:]
        )
    ):
        return
    left = a.set_index("as_of_date")
    right = b.set_index("as_of_date")
    dates = left.index.intersection(right.index)
    lft, rgt = left.loc[dates], right.loc[dates]
    different = (lft.target_start != rgt.target_start) | (
        lft.target_end != rgt.target_end
    )
    facts = (lft.direction != rgt.direction) | (
        lft.target_return_pct != rgt.target_return_pct
    )
    for event in EVENTS[2:]:
        facts |= event_values(lft, event) != event_values(rgt, event)
    raise ValueError(
        f"missing={len(a) - len(dates)} extra={len(b) - len(dates)} windows={different.sum()} facts={(facts & ~different).sum()}"
    )


def event_values(frame, event):
    if not np.isfinite(frame.target_return_pct.to_numpy(dtype=float)).all():
        raise ValueError("Нет фактической доходности")
    if event in CLASSES:
        return (frame.direction == event).to_numpy(dtype=float)
    if event in frame:
        return frame[event].to_numpy(dtype=float)
    side, x = event.split("_")
    values = frame.target_return_pct.to_numpy()
    return ((values if side == "up" else -values) >= float(x)).astype(float)


def losses(frame, event):
    y = event_values(frame, event)
    p = frame["p_" + event].to_numpy(float)
    if not (np.isfinite(p) & (p >= 0) & (p <= 1)).all() or not np.isfinite(y).all():
        raise ValueError("Некорректная вероятность или метка")
    return -np.log(np.clip(np.where(y, p, 1 - p), EPS, 1 - EPS)), (y - p) ** 2, p - y


def scores(frame):
    if frame.empty or not frame.direction.isin(CLASSES).all():
        raise ValueError("Нет полных исходов")
    metrics = {"rows": len(frame)}
    p = frame[["p_" + k for k in CLASSES]].to_numpy(float)
    if not np.allclose(p.sum(axis=1), 1, atol=1e-9, rtol=0) or (p < 0).any():
        raise ValueError("Нарушена сумма вероятностей")
    truth = frame.direction.to_numpy()[:, None] == np.array(CLASSES)
    top = p.argmax(axis=1)
    clipped = p.clip(EPS, 1 - EPS)
    metrics["multiclass_log_loss"] = float(
        -np.log((clipped / clipped.sum(axis=1, keepdims=True))[truth]).mean()
    )
    metrics["multiclass_brier"] = float(((p - truth) ** 2).sum(axis=1).mean())
    metrics["accuracy"] = float((top == truth.argmax(axis=1)).mean())
    recalls = []
    for i, k in enumerate(CLASSES):
        mask = truth[:, i]
        recall = float((top[mask] == i).mean()) if mask.any() else None
        metrics[k + "_recall"] = recall
        if recall is not None:
            recalls.append(recall)
    metrics["balanced_accuracy"] = float(np.mean(recalls))
    for k in (*EVENTS, "flat"):
        ll, br, bias = losses(frame, k)
        metrics.update(
            {
                k + "_log_loss": float(ll.mean()),
                k + "_brier": float(br.mean()),
                k + "_bias": float(bias.mean()),
                k + "_count": int(event_values(frame, k).sum()),
            }
        )
    return metrics


def reliability(frame, event):
    p = frame["p_" + event].to_numpy()
    y = event_values(frame, event)
    result = []
    for low, h in zip(EDGES[:-1], EDGES[1:], strict=True):
        mask = (p >= low) & ((p < h) if h < 1 else (p <= h))
        n = int(mask.sum())
        freq = float(y[mask].mean()) if n else None
        avg = float(p[mask].mean()) if n else None
        # Wilson interval is descriptive; release comparisons use time blocks below.
        interval = None
        if n:
            z = 1.96
            mid = (freq + z * z / (2 * n)) / (1 + z * z / n)
            half = (
                z
                * np.sqrt(freq * (1 - freq) / n + z * z / (4 * n * n))
                / (1 + z * z / n)
            )
            interval = [float(mid - half), float(mid + half)]
        result.append(
            dict(
                event=event,
                low=low,
                high=h,
                rows=n,
                mean=avg,
                frequency=freq,
                gap=avg - freq if n else None,
                interval=interval,
                rare=n < PROTOCOL["rare"],
            )
        )
    return result


def strides(frame):
    for offset, part in frame.groupby(frame.ordinal % HORIZON):
        if (part.ordinal.diff().dropna() < HORIZON).any() or (
            part.target_start <= part.target_end.shift()
        ).any():
            raise ValueError("Целевые сессии пересекаются")
        yield int(offset), part


def time_blocks(frame, size):
    idx = np.arange(len(frame))
    starts = (
        frame.segment.ne(frame.segment.shift()) | frame.ordinal.diff().ne(1)
    ).to_numpy()
    return [
        idx[i : i + size]
        for i in range(len(idx) - size + 1)
        if not starts[i + 1 : i + size].any()
    ]


def paired(frame, reference, event, size=10, repeats=2000):
    require_aligned(frame, reference)
    windows = time_blocks(frame, size)
    ll, br, bias = losses(frame, event)
    ref_ll, ref_br, _ = losses(reference, event)
    rng = np.random.default_rng(PROTOCOL["seed"])
    names = ["log_loss", "brier", "overconfidence"]
    if len(frame) < 2 * size or not windows or len(np.unique(windows)) != len(frame):
        return dict.fromkeys(names)
    samples = rng.integers(
        len(windows), size=(repeats, int(np.ceil(len(frame) / size)))
    )
    values = np.column_stack([ll - ref_ll, br - ref_br, bias])
    means = values[np.array(windows)].mean(axis=1)
    centered = means[samples].mean(axis=1) - means.mean(axis=0) + values.mean(axis=0)
    bounds = np.quantile(centered, [0.025, 0.975], axis=0)
    return {
        name: dict(
            mean=float(values[:, i].mean()),
            lower=float(bounds[0, i]),
            upper=float(bounds[1, i]),
        )
        for i, name in enumerate(names)
    }


PROTOCOL.update(
    grid={
        "logistic": [0.1, 1, 10],
        "boost_depth": [2, 3],
        "rounds": [50, 100],
        "learning_rate": 0.05,
    },
    selection_sets=["short", "short+each", "all"],
    calibration=["raw", "sigmoid", "isotonic"],
    binning=["binary", "five@1", "five@2", "seven"],
    baseline_tie="expanding",
    reject_bias="positive lower bound of 95% interval in both periods",
    regimes="training rms_20 quartiles and abs(R5) 90th percentile",
    gap="purge all targets ending on/after next forecast, three expanding outer and inner splits",
)
