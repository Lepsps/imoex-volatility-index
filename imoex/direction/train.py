"""Fit and freeze a direction candidate. No automatic activation."""

import argparse
import hashlib
import json
import platform
from itertools import product
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from imoex import ROOT
from imoex.direction import evaluation as de
from imoex.market.iss import DEFAULT_CALENDAR, read_main_session_calendar
from imoex.ml.evaluation import (
    TEST_START,
    VALIDATION_START,
    direction_columns,
    direction_coverage,
    feature_audit,
)
from imoex.ml.features import (
    DEFAULT_SNAPSHOT,
    DIRECTION_GROUPS,
    build_direction_features,
    build_direction_targets,
    training_history,
)

FIELDS = [
    "as_of_date",
    "target_start",
    "target_end",
    "segment",
    "ordinal",
    "direction",
    "target_return_pct",
    "rms_20",
    "up_1",
    "up_2",
    "down_1",
    "down_2",
]
PROBS = ["p_" + k for k in (*de.EVENTS, "flat")]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )


def dataset(rows):
    features = build_direction_features(rows)
    targets = build_direction_targets(rows)
    return features.join(targets.drop(columns="as_of_date")).assign(
        segment=[r.segment for r in rows], ordinal=np.arange(len(rows))
    )


def baselines(history, dates):
    """Cumulative counts, indexed by the last strictly matured outcome."""
    past = history.dropna(subset=["target_end"]).sort_values("target_end")
    events = [*de.EVENTS, "flat"]
    sums = np.vstack(
        (
            np.zeros(len(events)),
            np.column_stack([de.event_values(past, k) for k in events]).cumsum(axis=0),
        )
    )
    ends = past.target_end.searchsorted(dates.as_of_date, side="left")
    if (ends == 0).any():
        raise ValueError("Нет предшествующих фактов")
    result = {}
    for name, start in [
        ("expanding", np.zeros_like(ends)),
        ("last252", np.maximum(0, ends - 252)),
    ]:
        n = ends - start
        table = dates[FIELDS].copy()
        table["n"] = n
        table[PROBS] = (sums[ends] - sums[start]) / n[:, None]
        result[name] = table
    return result


def validate(df):
    probs = df[PROBS].to_numpy(dtype=float)
    if not (np.isfinite(probs) & (probs >= 0) & (probs <= 1)).all() or not np.allclose(
        df.p_up + df.p_down + df.p_flat, 1, rtol=0, atol=1e-9
    ):
        raise ValueError("Нарушена сумма или диапазон вероятностей")
    for sign in ("up", "down"):
        base = "p_" + sign
        if ((df[base + "_2"] > df[base + "_1"]) | (df[base + "_1"] > df[base])).any():
            raise ValueError("Нарушен порядок порогов")


def fit(train, group, params, bins):
    columns = direction_columns(group)
    sign = train.direction
    # Interval IDs: -3 and 3 denote tails beyond 2%, +/-2 beyond 1%.
    side = np.where(sign == "up", 1, np.where(sign == "down", -1, 0))
    width = np.ones(len(sign), dtype=int)
    for k in (1, 2):
        if bins in ("seven", f"five@{k}"):
            width += np.where(train[f"up_{k}"] | train[f"down_{k}"], 1, 0)
    labels = side * width
    if bins == "binary":
        labels = (labels > 0).astype(int)
        expected = {0, 1}
    else:
        count = 3 if bins == "seven" else 2
        expected = set(range(-count, count + 1)) - {0}
    if not expected.issubset(set(labels)) or not (sign == "down").any():
        raise ValueError("Нет обязательного класса")
    if "C" in params:
        classifier = make_pipeline(
            StandardScaler(),
            LogisticRegression(**params, max_iter=1000, random_state=42),
        )
    else:
        classifier = HistGradientBoostingClassifier(
            **params, learning_rate=0.05, early_stopping=False, random_state=42
        )
    classifier.fit(train[columns], labels)
    rates = {}
    for s in ("up", "down"):
        sample = train.loc[sign == s]
        for k in (1, 2):
            rates[f"{s}_{k}"] = float(sample[f"{s}_{k}"].mean())
    return dict(
        model=classifier,
        columns=columns,
        bins=bins,
        tail_rates=rates,
        flat=float(((sign == "flat").sum() + 0.5) / ((sign != "up").sum() + 1)),
        calibrator=None,
    )


def predict(model, frame):
    classifier = model["model"]
    mass = classifier.predict_proba(frame[model["columns"]])
    ids = classifier.classes_
    up = mass[:, ids > 0].sum(axis=1)
    neg = mass[:, ids < 0].sum(axis=1)
    bins = model["bins"]
    q = model["flat"]
    if bins != "binary" and 0 in ids:
        flat = mass[:, ids == 0].ravel()
        q = np.divide(flat, flat + neg, out=np.zeros_like(flat), where=flat + neg > 0)
    calibrated = up
    cal = model["calibrator"]
    if cal is not None:
        calibrated = (
            cal.predict(up)
            if isinstance(cal, IsotonicRegression)
            else cal.predict_proba(up.reshape(-1, 1))[:, 1]
        )
    result = frame[[c for c in FIELDS if c in frame]].copy()
    result["p_up"] = calibrated
    result["p_flat"] = (1 - calibrated) * q
    result["p_down"] = (1 - calibrated) * (1 - q)
    for sign, polarity, total in [("up", 1, up), ("down", -1, neg)]:
        rates = model["tail_rates"]
        r1, r2 = rates[sign + "_1"], rates[sign + "_2"]
        if bins != "binary":
            tail = mass[:, ids * polarity >= 2].sum(axis=1)
            frac = np.clip(
                np.divide(tail, total, out=np.zeros_like(total), where=total > 0), 0, 1
            )
            if bins == "seven":
                r1 = frac
                far = mass[:, ids * polarity == 3].ravel()
                r2 = np.minimum(
                    r1, np.divide(far, total, out=np.zeros_like(total), where=total > 0)
                )
            elif bins == "five@1":
                r1, r2 = frac, frac * (r2 / r1)
            else:
                r1, r2 = frac + (1 - frac) * ((r1 - r2) / (1 - r2)), frac
        result[f"p_{sign}_1"] = result["p_" + sign] * r1
        result[f"p_{sign}_2"] = result["p_" + sign] * r2
    validate(result)
    return result


def fit_calibrated(past, group, params, bins):
    model = fit(past, group, params, bins)
    predictions = []
    for inner, control in de.calibration_blocks(past):
        try:
            predictions.append(predict(fit(inner, group, params, bins), control))
        except ValueError as exc:
            if str(exc) != "Нет обязательного класса":
                raise
            return {"raw": model}
    oof = pd.concat(predictions)
    y = de.event_values(oof, "up")
    x = oof.p_up.to_numpy()
    models = {"raw": model}
    for method in ["sigmoid", "isotonic"]:
        if de.can_calibrate(method, y):
            cal = (
                LogisticRegression(C=1e4).fit(x.reshape(-1, 1), y)
                if method == "sigmoid"
                else IsotonicRegression(out_of_bounds="clip").fit(x, y)
            )
            models[method] = dict(model, calibrator=cal)
    return models


def validate_family(folds, group, params, bins):
    blocks = []
    for i, (past, control) in enumerate(folds):
        models = fit_calibrated(past, group, params, bins)
        blocks.append(
            {
                name: predict(model, control).assign(fold=i)
                for name, model in models.items()
            }
        )
    return {
        name: pd.concat([b[name] for b in blocks])
        for name in blocks[0]
        if all(name in b for b in blocks)
    }


def grid():
    # Full binary grid. Fixed low-complexity comparisons for the joint distributions.
    for group in [*DIRECTION_GROUPS, "all"]:
        for c in (0.1, 1.0, 10.0):
            yield group, dict(C=c), "binary"
        for depth, rounds in product([2, 3], [50, 100]):
            yield group, dict(max_depth=depth, max_iter=rounds), "binary"
    for group in ("short", "all"):
        for bins in ("five@1", "five@2", "seven"):
            yield group, dict(C=1.0), bins
    yield "short", dict(max_depth=2, max_iter=50), "seven"


def source_hashes():
    sources = (
        "imoex/ml/features.py",
        "imoex/market/iss.py",
        "imoex/market/download.py",
        "imoex/ml/evaluation.py",
        "imoex/direction/evaluation.py",
        "imoex/direction/train.py",
    )
    return {name: digest(ROOT / name) for name in sources}


def protocol(snapshot, calendar):
    return json.loads(
        json.dumps(
            dict(
                de.PROTOCOL,
                inputs={
                    p.name: digest(p)
                    for p in (
                        snapshot,
                        snapshot.with_suffix(".meta.json"),
                        calendar,
                        ROOT / "uv.lock",
                    )
                },
                versions=dict(
                    python=platform.python_version(),
                    sklearn=sklearn.__version__,
                    numpy=np.__version__,
                    pandas=pd.__version__,
                    joblib=joblib.__version__,
                ),
                features=DIRECTION_GROUPS,
                candidates=list(grid()),
                sigmoid_C=1e4,
                event_calibration="calibrate growth; preserve conditional masses of nested events",
                folds_plan="three consecutive outer blocks; first quarter of history warms up three inner folds",
                code=source_hashes(),
            )
        )
    )


def log_blocks(folds, final):
    def dates(frame):
        return {
            "dates": frame.as_of_date.dt.strftime("%Y-%m-%d").tolist(),
            "counts": {
                k: int(de.event_values(frame, k).sum()) for k in (*de.EVENTS, "flat")
            },
        }

    results = []
    for past, control in [*folds, (final, final.iloc[:0])]:
        results.append(
            dict(
                train=dates(past),
                control=dates(control),
                calibration=[
                    dict(train=dates(a), check=dates(b))
                    for a, b in de.calibration_blocks(past)
                ],
            )
        )
    return results


def select(history, out):
    base = history.dropna(subset=direction_columns("all") + ["target_end"])
    past = base[base.target_end < TEST_START]
    validation = past[past.as_of_date >= VALIDATION_START]
    folds = list(de.blocks(past, validation))
    dump(out / "splits.json", log_blocks(folds, past))
    refs = baselines(history, validation)
    reports = []
    summaries = []
    reliability = []
    options = {}
    skipped = []

    def record(name, table):
        de.require_aligned(validation, table)
        measured = de.scores(table)
        reports.append(table.assign(method=name))
        bins = [item for e in de.EVENTS for item in de.reliability(table, e)]
        reliability.extend(dict(item, method=name) for item in bins)
        ece = sum(
            abs(b["gap"]) * b["rows"] for b in bins if b["event"] == "up" and b["rows"]
        ) / len(table)
        if "fold" not in table:
            table = table.assign(
                fold=np.repeat(np.arange(len(folds)), [len(x[1]) for x in folds])
            )
        scores = [de.scores(block) for _, block in table.groupby("fold")]
        summaries.append(
            dict(
                method=name,
                **measured,
                worst_fold=max(s["up_log_loss"] for s in scores),
                calibration_error=ece,
                **{f"fold_{i}": s["up_log_loss"] for i, s in enumerate(scores)},
            )
        )

    for name, table in refs.items():
        record(name, table)
    accuracy = np.sign(validation.return_5_pct) == np.sign(validation.target_return_pct)
    reports.append(
        validation[FIELDS].assign(
            method="momentum_sign", signed_prediction=np.sign(validation.return_5_pct)
        )
    )
    summaries.append(
        dict(
            method="momentum_sign", accuracy=float(accuracy.mean()), rows=len(accuracy)
        )
    )
    references = {
        event: min(refs, key=lambda k: de.losses(refs[k], event)[0].mean())
        for event in de.EVENTS
    }
    for i, (group, params, scheme) in enumerate(grid()):
        try:
            family = validate_family(folds, group, params, scheme)
        except ValueError as exc:
            if str(exc) != "Нет обязательного класса":
                raise
            skipped.append(dict(index=i, reason=str(exc)))
            continue
        for method in de.PROTOCOL["calibration"]:
            if method not in family:
                skipped.append(
                    dict(
                        index=i,
                        method=method,
                        reason="недостаточная поддержка на одном из блоков",
                    )
                )
                continue
            name = f"{group}/{scheme}/{json.dumps(params, sort_keys=True)}/{method}"
            options[name] = (group, params, scheme, method)
            record(name, family[method])
    scores = pd.DataFrame(summaries)
    candidates = scores[scores.method.isin(options)].copy()
    candidates["boost"] = candidates.method.str.contains("max_depth")
    pool = candidates[
        candidates.up_log_loss <= candidates.up_log_loss.min() + de.PROTOCOL["tie"]
    ]
    winner = (
        pool.sort_values(
            ["up_brier", "worst_fold", "calibration_error", "boost", "method"]
        )
        .iloc[0]
        .method
    )
    scores.to_csv(out / "validation_metrics.csv", index=False)
    pd.concat(reports).to_csv(out / "validation_predictions.csv", index=False)
    pd.DataFrame(reliability).to_csv(out / "calibration.csv", index=False)
    dump(out / "skipped.json", skipped)
    group, params, scheme, method = options[winner]
    model = fit_calibrated(past, group, params, scheme)[method]
    initial = folds[0][0]
    by_name = scores.set_index("method")
    decisions = {}
    for event, ref in references.items():
        ll = float(
            by_name.at[winner, event + "_log_loss"]
            - by_name.at[ref, event + "_log_loss"]
        )
        br = float(
            by_name.at[winner, event + "_brier"] - by_name.at[ref, event + "_brier"]
        )
        decisions[event] = dict(
            delta_log_loss=ll, delta_brier=br, eligible=ll < 0 and br <= 0
        )
    return model, dict(
        validation_events=decisions,
        winner=winner,
        group=group,
        parameters=params,
        scheme=scheme,
        calibration=method,
        baselines=references,
        train_rows=len(past),
        flat_count=int((past.direction == "flat").sum()),
        q_flat=model["flat"],
        features=model["columns"],
        classes=model["model"].classes_.tolist(),
        regimes=[float(initial.rms_20.quantile(q)) for q in (0.25, 0.75)],
        large=float(initial.target_return_pct.abs().quantile(0.9)),
    )


def train(snapshot, calendar, out):
    out.mkdir(parents=True, exist_ok=True)
    file = out / "protocol.json"
    contract = protocol(snapshot, calendar)
    if not file.exists():
        dump(file, contract)
        print("Протокол сохранён. Проверьте его и повторите команду для обучения.")
        return
    if json.loads(file.read_text()) != contract:
        raise ValueError("Изменился протокол эксперимента или входы")
    if (out / "metadata.json").exists():
        raise ValueError("Кандидат уже зафиксирован. Используйте новый каталог")
    rows, source = training_history(
        snapshot, calendar=read_main_session_calendar(calendar)
    )
    if source["last"] != str(de.CUTOFF.date()):
        raise ValueError("Нарушена граница снимка")
    feats = build_direction_features(rows)
    targets = build_direction_targets(rows)
    dates, counts = direction_coverage(rows, feats, targets)
    dates.to_csv(out / "eligible_dates.csv", index=False)
    counts.to_csv(out / "coverage.csv", index=False)
    feature_audit(feats).to_csv(out / "feature_audit.csv", index=False)
    pretest = [r for r in rows if r.trade_date < TEST_START.date()]
    model, meta = select(dataset(pretest), out)
    if contract != protocol(snapshot, calendar):
        raise ValueError("Входы изменились во время обучения")
    joblib.dump(model, out / "model.joblib")
    names = [
        "model.joblib",
        "protocol.json",
        "splits.json",
        "skipped.json",
        "validation_metrics.csv",
        "validation_predictions.csv",
        "calibration.csv",
        "coverage.csv",
        "eligible_dates.csv",
        "feature_audit.csv",
    ]
    meta.update(
        horizon=5,
        thresholds=[1, 2],
        versions=contract["versions"],
        sha256={p: digest(out / p) for p in names},
    )
    meta["model_version"] = version_id(meta)
    dump(out / "metadata.json", meta)
    print(meta["model_version"], meta["winner"], meta["baselines"])


def version_id(meta):
    data = {k: v for k, v in meta.items() if k != "model_version"}
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:16]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT)
    parser.add_argument("--calendar", type=Path, default=DEFAULT_CALENDAR)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--evaluate", choices=["historical", "fresh"])
    parser.add_argument("--database", type=Path)
    args = parser.parse_args()
    if args.evaluate:
        from imoex.direction.release import fresh, historical

        if args.evaluate == "historical":
            print(historical(args.artifacts, args.snapshot, args.calendar)["rows"])
        elif args.database:
            print(fresh(args.artifacts, args.database)["status"])
        else:
            parser.error("Нужна копия базы --database")
        return
    train(args.snapshot, args.calendar, args.artifacts)


if __name__ == "__main__":
    main()
