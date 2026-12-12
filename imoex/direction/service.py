"""Direction release policy, private observations and immutable publications."""

import json
import logging
import os
import re
import tempfile
from dataclasses import dataclass
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd

from imoex import ROOT
from imoex.direction import train as td
from imoex.direction.release import check_freeze, decide, hashes, read_json, verified
from imoex.ml.features import HORIZON
from imoex.service.storage import price_rows, store

DEFAULT = ROOT / "direction_artifacts"
LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class Bundle:
    version: str
    model: dict
    history: list
    permitted: set
    first_session: str | None = None
    references: dict | None = None
    method: str = "logistic"


def point(version, as_of, values, permitted):
    thresholds = []
    for level in (1, 2):
        up, down = (
            values[f"p_{s}_{level}"] if f"{s}_{level}" in permitted else None
            for s in ("up", "down")
        )
        if up is not None or down is not None:
            thresholds.append(
                dict(
                    threshold_pct=level,
                    p_up_at_least_threshold=up,
                    p_down_at_least_threshold=down,
                )
            )
    return dict(
        model_version=version,
        as_of_date=str(as_of),
        horizon=HORIZON,
        method=values.get("model_method"),
        reference_up=values.get("reference_up"),
        reference_down=values.get("reference_down"),
        p_up=values["p_up"],
        p_down=values["p_down"],
        p_flat=values["p_flat"],
        thresholds=thresholds,
    )


def load_bundle(folder, experimental=False):
    meta, model = verified(folder)
    freeze = check_freeze(folder, meta)
    version = meta["model_version"]
    permitted = set()
    if not experimental:
        decision = read_json(folder / "release_decision.json")
        if (
            decision["model_version"] != version
            or decision["status"] != "approved"
            or decision["freeze_sha256"] != td.digest(folder / "freeze.json")
            or decision["sha256"] != hashes(folder, "fresh")
        ):
            raise ValueError("Нет подтверждения допуска")
        test = read_json(folder / "test_summary.json")
        fresh = read_json(folder / "fresh_summary.json")
        gate = decide(test, fresh, meta["validation_events"])
        if (
            fresh["model_version"] != version
            or gate["status"] != "approved"
            or gate["events"] != decision["events"]
        ):
            raise ValueError("Не пройдена проверка решения")
        permitted = {
            k
            for k, item in gate["events"].items()
            if item["status"] == "approved" and meta["validation_events"][k]["eligible"]
        }
    report = pd.read_csv(folder / "test_predictions.csv")
    test = report[report.method == "candidate"].copy()
    method = "logistic" if "C" in meta["parameters"] else "boost"
    test["model_method"] = method
    for side in ("up", "down"):
        ref = report[report.method == meta["baselines"][side]].set_index("as_of_date")
        test["reference_" + side] = test.as_of_date.map(ref["p_" + side])
    td.validate(test)
    history = [
        dict(
            point(version, row["as_of_date"], row, permitted),
            target_start=row["target_start"],
            target_end=row["target_end"],
            actual_return_pct=row["target_return_pct"],
            direction=row["direction"],
        )
        for row in test.to_dict("records")
    ]
    return Bundle(
        version,
        model,
        history,
        permitted,
        freeze["observation"]["first_session"],
        meta["baselines"],
        method,
    )


def from_pointer(root, shadow=False):
    pointer = root / ("candidate.json" if shadow else "active_model.json")
    version = read_json(pointer)["model_version"]
    if not re.fullmatch("[0-9a-f]{16}", version):
        raise ValueError("Некорректная версия направления")
    bundle = load_bundle(root / version, shadow)
    if version != bundle.version:
        raise ValueError("Разные версии направления")
    return bundle


def activate(root, version, shadow=False):
    if (
        not re.fullmatch("[0-9a-f]{16}", version)
        or load_bundle(root / version, shadow).version != version
    ):
        raise ValueError("Нет подходящей версии")
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        pending = Path(tmp) / "pointer"
        td.dump(pending, dict(model_version=version))
        os.replace(
            pending, root / ("candidate.json" if shadow else "active_model.json")
        )


def update_outcomes(db, rows, affected):
    keys = {
        r[0]
        for r in db.execute(
            "SELECT DISTINCT as_of_date FROM direction_forecasts WHERE target_end IS NULL"
        )
    }
    if not keys and not affected:
        return
    if affected:
        keys.update(
            r[0]
            for r in db.execute("SELECT DISTINCT as_of_date FROM direction_forecasts")
        )
    for i, base in enumerate(rows):
        if str(base.trade_date) not in keys:
            continue
        future = [r for r in rows[i + 1 : i + HORIZON + 1] if r.segment == base.segment]
        first = last = actual = None
        if len(future) == HORIZON:
            first, last = str(future[0].trade_date), str(future[-1].trade_date)
            start = Decimal(str(base.close))
            actual = float(100 * (Decimal(str(future[-1].close)) - start) / start)
        db.execute(
            """UPDATE direction_forecasts SET ordinal=?,segment=?,completed=?,target_start=?,target_end=?,
                        actual_return_pct=? WHERE as_of_date=?""",
            (i, base.segment, len(future), first, last, actual, str(base.trade_date)),
        )


class InsufficientHistory(ValueError):
    pass


def record(db, bundle, origin, expected=None):
    if origin not in ("published", "shadow", "offline"):
        raise ValueError("Неверный вид публикации")
    last = db.execute("SELECT MAX(trade_date) FROM daily_prices").fetchone()[0]
    if not last or expected and str(expected) != last:
        raise InsufficientHistory("Изменилась дата данных")
    key = (last, bundle.version)
    # A displayed experiment is computed from prices, never from private observations.
    prior = (
        None
        if origin == "offline"
        else db.execute(
            "SELECT * FROM direction_forecasts WHERE as_of_date=? AND model_version=?",
            key,
        ).fetchone()
    )
    now = datetime.now(UTC).isoformat()
    if prior and prior["origin"] == "offline" and prior["published_at_utc"] is None:
        db.execute(
            "DELETE FROM direction_forecasts WHERE as_of_date=? AND model_version=?",
            key,
        )
        prior = None
    if prior:
        values = json.loads(prior["probabilities"])
        td.validate(pd.DataFrame([values]))
        if origin == "published" and not prior["published_at_utc"]:
            db.execute(
                "UPDATE direction_forecasts SET published_at_utc=?,permitted=? WHERE as_of_date=? AND model_version=?",
                (now, json.dumps(sorted(bundle.permitted)), *key),
            )
    else:
        rows = price_rows(db)
        data = (
            td.build_direction_features(rows)
            if origin == "offline"
            else td.dataset(rows)
        )
        current = data.tail(1)
        if not np.isfinite(current[bundle.model["columns"]].to_numpy()).all():
            raise InsufficientHistory("Недостаточно непрерывных закрытий")
        values = td.predict(bundle.model, current)[td.PROBS].iloc[0].to_dict()
        values["model_method"] = bundle.method
        if origin == "offline":
            return point(bundle.version, last, values, bundle.permitted)
        refs = td.baselines(data, current)
        for side in ("up", "down"):
            name = (bundle.references or {}).get(side, "expanding")
            values["reference_" + side] = float(refs[name]["p_" + side].iloc[0])
        source = db.execute("SELECT status FROM refresh_state WHERE id=1").fetchone()
        db.execute(
            """INSERT INTO direction_forecasts(as_of_date,model_version,recorded_at_utc,origin,
            published_at_utc,source,probabilities,expanding,last252,signed_prediction,rms_20,permitted,ordinal,segment)
            VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                *key,
                now,
                origin,
                now if origin == "published" else None,
                source[0] if source else "snapshot",
                json.dumps(values),
                *(
                    json.dumps(refs[k][td.PROBS].iloc[0].to_dict())
                    for k in ("expanding", "last252")
                ),
                int(np.sign(current.return_5_pct.iloc[0])),
                float(current.rms_20.iloc[0]),
                json.dumps(sorted(bundle.permitted)),
                len(rows) - 1,
                rows[-1].segment,
            ),
        )
    return point(bundle.version, last, values, bundle.permitted)


def publish(database, bundle, origin="published"):
    with store(database) as db, db:
        db.execute("BEGIN IMMEDIATE")
        return record(db, bundle, origin)


def journal(db):
    from imoex.service.forecast import publication_status

    result = []
    vectors = []
    for r in db.execute(
        "SELECT * FROM direction_forecasts WHERE published_at_utc IS NOT NULL ORDER BY as_of_date,model_version"
    ):
        values = json.loads(r["probabilities"])
        vectors.append(values)
        actual = r["actual_return_pct"]
        status = publication_status(
            datetime.fromisoformat(r["published_at_utc"]),
            date.fromisoformat(r["target_start"]) if r["target_start"] else None,
            completed=actual is not None,
        )
        result.append(
            dict(
                point(
                    r["model_version"],
                    r["as_of_date"],
                    values,
                    set(json.loads(r["permitted"])),
                ),
                target_start=r["target_start"],
                target_end=r["target_end"],
                actual_return_pct=actual,
                direction=None
                if actual is None
                else "up"
                if actual > 0
                else "down"
                if actual < 0
                else "flat",
                completed=r["completed"],
                published_at_utc=r["published_at_utc"],
                evaluation_status=status,
            )
        )
    if vectors:
        td.validate(pd.DataFrame(vectors))
    return result


def public_log(database):
    with store(database) as db:
        return journal(db)


def optional_bundle(demo=None):
    try:
        return load_bundle(demo, True) if demo else from_pointer(DEFAULT)
    except FileNotFoundError as e:
        if demo or (DEFAULT / "active_model.json").exists():
            LOG.warning("Неполный комплект направления: %s", e)
    except Exception:
        LOG.exception("Недоступен дополнительный прогноз направления")
    return None


def dashboard(db, expected, bundle, demo):
    response = dict(
        direction=None,
        direction_experimental=demo and bundle is not None,
        direction_history=[],
        direction_published=[],
        direction_status="unavailable",
    )
    try:
        if bundle:
            response["direction_history"] = bundle.history
            db.execute("SAVEPOINT direction")
            try:
                prediction = record(
                    db, bundle, "offline" if demo else "published", expected
                )
            except Exception:
                db.execute("ROLLBACK TO direction")
                raise
            finally:
                db.execute("RELEASE direction")
            response.update(
                direction=prediction,
                direction_status="experimental" if demo else "ready",
            )
    except InsufficientHistory:
        response["direction_status"] = "insufficient_history"
    except Exception:
        LOG.exception("Недоступен дополнительный прогноз направления")
    try:
        response["direction_published"] = journal(db)
    except Exception:
        LOG.exception("Недоступен журнал направления")
    return response


def observation_report(db, bundle, latest):
    from imoex.direction.release import screening

    records = pd.read_sql_query(
        "SELECT * FROM direction_forecasts WHERE model_version=?",
        db,
        params=(bundle.version,),
        parse_dates=["as_of_date", "target_start", "target_end"],
    )
    start = (
        bundle.first_session
        or db.execute("SELECT last_date FROM snapshot_state").fetchone()[0]
    )
    observed = (
        set(records.as_of_date.dt.strftime("%Y-%m-%d")) if len(records) else set()
    )
    rows = price_rows(db)
    missed = [
        r.trade_date
        for r in rows
        if start <= str(r.trade_date) < latest and str(r.trade_date) not in observed
    ]
    replay = []
    if missed:
        frame = td.build_direction_features(rows)
        subset = frame.loc[frame.as_of_date.dt.date.isin(missed)].dropna(
            subset=bundle.model["columns"]
        )
        if len(subset):
            for r in td.predict(bundle.model, subset).to_dict("records"):
                replay.append(
                    dict(
                        as_of_date=str(r["as_of_date"].date()),
                        origin="replay",
                        **{k: r[k] for k in td.PROBS},
                    )
                )
    return dict(
        model_version=bundle.version,
        missed=list(map(str, missed)),
        replay=replay,
        counts=screening(records, bundle.version, start + "T00:00:00+03:00")
        .value_counts()
        .to_dict(),
    )
