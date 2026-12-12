"""One-time evaluation and independently gated direction releases."""

import hashlib
import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime

import joblib
import numpy as np
import pandas as pd

from imoex.direction import evaluation as de
from imoex.direction import train as td
from imoex.market.iss import read_main_session_calendar
from imoex.ml.evaluation import direction_columns
from imoex.ml.features import training_history


def screening(df, version, frozen_at):
    if df.empty:
        return pd.Series(index=df.index, dtype=str)
    if not df.model_version.eq(version).all() or df.as_of_date.duplicated().any():
        raise ValueError("Разные версии или повторные даты")
    recorded = pd.to_datetime(df.recorded_at_utc, utc=True, format="mixed")
    when = recorded.dt.tz_convert("Europe/Moscow").dt.tz_localize(None).dt.normalize()
    frozen = pd.Timestamp(frozen_at)
    cutoff = frozen.tz_convert("Europe/Moscow").tz_localize(None).normalize()
    labels = pd.Series(
        np.select(
            [
                df.origin.ne("shadow"),
                (df.as_of_date <= de.CUTOFF)
                | (recorded < frozen)
                | (df.as_of_date < cutoff),
                df.actual_return_pct.isna() | df.target_end.isna(),
                df.target_start.isna()
                | when.isna()
                | (when < df.as_of_date)
                | (when == df.target_start),
                when > df.target_start,
            ],
            [df.origin, "before_freeze", "pending", "unknown", "late"],
            default="selected",
        ),
        index=df.index,
    )
    extra = (
        df.loc[labels == "selected"]
        .sort_values("as_of_date")
        .iloc[de.PROTOCOL["required"] :]
    )
    labels.loc[extra.index] = "extra"
    return labels


def eligible(df, version, frozen_at):
    return df.loc[screening(df, version, frozen_at) == "selected"].sort_values(
        "as_of_date"
    )


def decide(test, fresh, validation=None):
    events = {}
    for k in de.EVENTS:
        reasons = []
        status = "approved"
        samples = [d["events"][k] for d in (test, fresh) if d.get("events")]
        if validation and not validation[k]["eligible"]:
            reasons.append("Не прошла предварительная проверка")
        if fresh["rows"] < de.PROTOCOL["required"] or len(samples) < 2:
            status = "insufficient_data"
            reasons.append("Нет 60 своевременных завершённых дат")
        else:
            if any(s["delta_log_loss"] >= 0 for s in samples):
                reasons.append("Нет преимущества по Log Loss на обоих периодах")
            if any(s["delta_brier"] > 0 for s in samples):
                reasons.append("Brier хуже ориентира")
            if all(
                s["bias_lower"] is not None and s["bias_lower"] > 0 for s in samples
            ):
                reasons.append("Завышение вероятности на обоих периодах")
            if reasons:
                status = "experimental"
            if any(
                s["count"] in (0, d["rows"])
                for s, d in zip(samples, (test, fresh), strict=True)
            ):
                status = "insufficient_data"
                reasons.append("В одном из периодов наблюдался только один исход")
        events[k] = dict(
            status=status,
            reasons=reasons,
            stable=status == "approved"
            and all(s["upper"] is not None and s["upper"] < 0 for s in samples),
        )
    statuses = {events[k]["status"] for k in ("up", "down")}
    status = (
        "insufficient_data"
        if "insufficient_data" in statuses
        else "experimental"
        if "experimental" in statuses
        else "approved"
    )
    return dict(
        status=status,
        events=events,
        historical_rows=test["rows"],
        fresh_rows=fresh["rows"],
    )


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _file_hash(path):
    # The validation report can be much larger than the model.
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _matches_relocation(version, current):
    # The frozen model predates the package move. Accept only the exact
    # audited source tree for this version, never a generic hash mismatch.
    fingerprint = hashlib.sha256(
        json.dumps(current, sort_keys=True).encode()
    ).hexdigest()
    return (version, fingerprint) == (
        "bdcdac32c4c9b19d",
        "1f11336edb66b979a5a74ba3457661b12192534ac162011415931b316ac230c0",
    )


def verified(out):
    meta = read_json(out / "metadata.json")
    if (
        meta["model_version"] != td.version_id(meta)
        or meta["horizon"] != 5
        or meta["thresholds"] != [1, 2]
    ):
        raise ValueError("Повреждены метаданные направления")
    required = {
        "model.joblib",
        "protocol.json",
        "validation_metrics.csv",
        "validation_predictions.csv",
        "calibration.csv",
        "splits.json",
        "skipped.json",
        "feature_audit.csv",
        "coverage.csv",
        "eligible_dates.csv",
    }
    if set(meta["sha256"]) != required or any(
        _file_hash(out / name) != sha for name, sha in meta["sha256"].items()
    ):
        raise ValueError("Повреждён комплект направления")
    if meta["versions"] != dict(
        python=td.platform.python_version(),
        sklearn=td.sklearn.__version__,
        numpy=np.__version__,
        pandas=pd.__version__,
        joblib=joblib.__version__,
    ):
        raise ValueError("Несовместимые библиотеки направления")
    contract = read_json(out / "protocol.json")
    if any(contract[k] != v for k, v in json.loads(json.dumps(de.PROTOCOL)).items()):
        raise ValueError("Изменились условия проверки")
    current = td.source_hashes()
    if contract["code"] != current and not _matches_relocation(
        meta["model_version"], current
    ):
        raise ValueError("Код расчёта изменился после фиксации кандидата")
    model = joblib.load(out / "model.joblib")
    cal = model["calibrator"]
    calibration = (
        "raw"
        if cal is None
        else "sigmoid"
        if isinstance(cal, td.LogisticRegression)
        else "isotonic"
        if isinstance(cal, td.IsotonicRegression)
        else None
    )
    if calibration != meta["calibration"]:
        raise ValueError("Некорректный калибратор")
    if (
        list(model["model"].feature_names_in_) != meta["features"]
        or model["columns"] != meta["features"]
        or model["model"].classes_.tolist() != meta["classes"]
        or model["bins"] != meta["scheme"]
    ):
        raise ValueError("Схема признаков или классов не совпала")
    return meta, model


def summarize(out, name, meta, forecast, refs, signs=None):
    methods = {"candidate": forecast, **refs}
    rows, metrics, bins = [], [], []
    low, high = meta["regimes"]
    for method, df in methods.items():
        de.require_aligned(forecast, df)
        td.validate(df)
        rows.append(df.assign(method=method))
        bins.extend(
            dict(item, method=method)
            for k in de.EVENTS
            for item in de.reliability(df, k)
        )
        slices = {
            "total": df,
            **{
                f"year_{year}": group
                for year, group in df.groupby(df.as_of_date.dt.year)
            },
            **{f"stride_{i}": group for i, group in de.strides(df)},
            "calm": df[df.rms_20 <= low],
            "volatile": df[df.rms_20 >= high],
            "up": df[df.direction == "up"],
            "down": df[df.direction == "down"],
            "large": df[df.target_return_pct.abs() >= meta["large"]],
        }
        for label, part in slices.items():
            metrics.append(
                dict(
                    method=method,
                    slice=label,
                    **(de.scores(part) if len(part) else {"rows": 0}),
                )
            )
    if signs is not None:
        rows.append(
            forecast[td.FIELDS].assign(method="momentum_sign", signed_prediction=signs)
        )
        metrics.append(
            dict(
                method="momentum_sign",
                slice="total",
                rows=len(forecast),
                accuracy=float((signs == np.sign(forecast.target_return_pct)).mean()),
            )
        )
    pred = out / f"{name}_predictions.csv"
    pd.concat(rows).to_csv(pred, index=False)
    pd.DataFrame(metrics).to_csv(out / f"{name}_metrics.csv", index=False)
    pd.DataFrame(bins).to_csv(out / f"{name}_calibration.csv", index=False)
    # Independent replay from the emitted CSV, without the classifier.
    saved = pd.read_csv(pred)
    events = {}
    for event in de.EVENTS:
        ref = meta["baselines"][event]
        data = de.paired(forecast, refs[ref], event)
        for method in ("candidate", ref):
            group = saved[saved.method == method]
            true = de.event_values(group, event)
            p = group["p_" + event].to_numpy()
            ll = -np.log(np.clip(np.abs(1 - true - p), de.EPS, 1 - de.EPS)).mean()
            br = np.mean(np.square(true - p))
            total = next(
                m for m in metrics if m["method"] == method and m["slice"] == "total"
            )
            if not np.allclose(
                [ll, br],
                [total[event + "_log_loss"], total[event + "_brier"]],
                atol=1e-10,
            ):
                raise ValueError("Проверка CSV не пройдена")
        ll, br, _ = de.losses(forecast, event)
        ll0, br0, _ = de.losses(refs[ref], event)
        events[event] = dict(
            baseline=ref,
            count=int(de.event_values(forecast, event).sum()),
            delta_log_loss=float((ll - ll0).mean()),
            delta_brier=float((br - br0).mean()),
            upper=data["log_loss"]["upper"] if data["log_loss"] else None,
            bias_lower=data["overconfidence"]["lower"]
            if data["overconfidence"]
            else None,
            intervals={
                str(size): de.paired(forecast, refs[ref], event, size)
                for size in de.PROTOCOL["blocks"]
            },
        )
    summary = dict(
        model_version=meta["model_version"], rows=len(forecast), events=events
    )
    td.dump(out / f"{name}_summary.json", summary)
    return summary


def hashes(out, prefix):
    return {
        f"{prefix}_{name}": _file_hash(out / f"{prefix}_{name}")
        for name in [
            "predictions.csv",
            "metrics.csv",
            "calibration.csv",
            "summary.json",
        ]
    }


def observation_rules(timestamp, calendar):
    day = pd.Timestamp(timestamp).tz_convert("Europe/Moscow").date()
    schedule = read_main_session_calendar(calendar)
    first = min((d for d, main in schedule.items() if d >= day and main), default=None)
    return dict(
        first_session=first.isoformat() if first else None,
        exclusions=[
            "before_freeze",
            "offline",
            "published",
            "replay",
            "pending",
            "late",
            "unknown",
        ],
        limit=de.PROTOCOL["required"],
    )


def historical(out, snapshot, calendar):
    meta, model = verified(out)
    frozen = out / "freeze.json"
    if frozen.exists():
        check_freeze(out, meta)
        return read_json(out / "test_summary.json")
    contract = read_json(out / "protocol.json")
    for p in (snapshot, snapshot.with_suffix(".meta.json"), calendar):
        if td.digest(p) != contract["inputs"][p.name]:
            raise ValueError("Вход не совпадает с экспериментом")
    if any(out.glob("test_*.csv")) or (out / "opened.json").exists():
        raise ValueError("Незавершённый исторический контроль")
    opened = datetime.now(UTC).isoformat()
    td.dump(out / "opened.json", dict(opened=opened))
    prices, _ = training_history(
        snapshot, calendar=read_main_session_calendar(calendar)
    )
    table = td.dataset(prices).dropna(subset=direction_columns("all") + ["target_end"])
    test = table[(table.as_of_date >= de.TEST_START) & (table.target_end <= de.CUTOFF)]
    results = summarize(
        out,
        "test",
        meta,
        td.predict(model, test),
        td.baselines(td.dataset(prices), test),
        np.sign(test.return_5_pct),
    )
    td.dump(
        frozen,
        dict(
            model_version=meta["model_version"],
            recorded_at_utc=opened,
            observation=observation_rules(opened, calendar),
            cutoff=str(de.CUTOFF.date()),
            sha256=hashes(out, "test"),
        ),
    )
    return results


def check_freeze(out, meta):
    frozen = read_json(out / "freeze.json")
    if frozen["model_version"] != meta["model_version"] or frozen["sha256"] != hashes(
        out, "test"
    ):
        raise ValueError("Изменились результаты исторического контроля")
    return frozen


def fresh(out, database):
    meta, _ = verified(out)
    version = meta["model_version"]
    frozen = check_freeze(out, meta)
    with closing(
        sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        db.execute("BEGIN")
        entries = pd.read_sql_query(
            "SELECT * FROM direction_forecasts WHERE model_version=? ORDER BY as_of_date",
            db,
            params=[version],
            parse_dates=["as_of_date", "target_start", "target_end"],
        )
    previous = out / "release_decision.json"
    if previous.exists():
        old = read_json(previous)
        if old.get("fresh_rows", 0) >= de.PROTOCOL["required"]:
            if old["sha256"] != hashes(out, "fresh") or old[
                "freeze_sha256"
            ] != td.digest(out / "freeze.json"):
                raise ValueError("Изменены контрольные отчёты")
            return old
        archive = out / "decisions"
        archive.mkdir(exist_ok=True)
        td.dump(archive / (td.digest(previous) + ".json"), old)
    labels = screening(entries, version, frozen["recorded_at_utc"])
    selected = entries.loc[labels == "selected"]
    entries[["as_of_date", "target_start", "target_end", "recorded_at_utc"]].assign(
        reason=labels
    ).to_csv(out / "observation_dates.csv", index=False)
    data = dict(rows=len(selected))
    files = {}
    if len(selected) >= de.PROTOCOL["required"]:

        def as_frame(key):
            frame = selected[
                [
                    "as_of_date",
                    "target_start",
                    "target_end",
                    "segment",
                    "ordinal",
                    "rms_20",
                ]
            ].copy()
            frame["target_return_pct"] = selected.actual_return_pct
            frame["direction"] = np.select(
                [selected.actual_return_pct > 0, selected.actual_return_pct < 0],
                ["up", "down"],
                default="flat",
            )
            for c in td.PROBS:
                frame[c] = selected[key].map(lambda v: json.loads(v)[c])
            for event in de.EVENTS[2:]:
                frame[event] = de.event_values(frame, event).astype(bool)
            return frame

        data = summarize(
            out,
            "fresh",
            meta,
            as_frame("probabilities"),
            {k: as_frame(k) for k in ("expanding", "last252")},
            selected.signed_prediction,
        )
        files = hashes(out, "fresh")
    decision = decide(
        read_json(out / "test_summary.json"), data, meta["validation_events"]
    )
    decision.update(
        model_version=version,
        sha256=files,
        freeze_sha256=td.digest(out / "freeze.json"),
        dates=selected.as_of_date.dt.strftime("%Y-%m-%d").tolist()
        if len(selected)
        else [],
        counts=labels.value_counts().to_dict(),
        skipped=int((~labels.isin(["selected", "extra"])).sum()),
    )
    td.dump(out / "release_decision.json", decision)
    return decision
