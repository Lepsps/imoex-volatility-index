"""Train, validate and persist the IMOEX volatility forecast."""

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import sys
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass, replace
from io import StringIO
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from imoex import ROOT
from imoex.market.download import read_snapshot
from imoex.market.iss import calendar_coverage, parse_main_session_calendar
from imoex.ml.evaluation import (
    TEST_START,
    VALIDATION_START,
    holdout_slices,
    score_predictions,
    split_by_time,
    summarize_part,
    validation_folds,
)
from imoex.ml.features import (
    CLOSE_FEATURES,
    DEFAULT_CLOSURES,
    DEFAULT_SNAPSHOT,
    HAR_FEATURES,
    HORIZON,
    OHLC_FEATURES,
    build_supervised,
    normalize_snapshot_history,
)

DEFAULT_ARTIFACTS = ROOT / "artifacts"
REPORT_NAMES = ("metrics.csv", "experiment_predictions.csv", "test_predictions.csv")
RELEASE_FORMAT = 2
BASELINES = {"rms_5": "rms_5", "rms_20": "rms_20"}
TIE_PP = 0.01


@dataclass(frozen=True)
class Candidate:
    name: str
    features: list[str]
    params: dict

    def fit(self, frame: pd.DataFrame):
        if self.name == "ridge":
            model = make_pipeline(StandardScaler(), Ridge(**self.params))
        else:
            model = HistGradientBoostingRegressor(
                loss="absolute_error",
                learning_rate=0.05,
                min_samples_leaf=20,
                early_stopping=False,
                random_state=42,
                **self.params,
            )
        model.fit(frame[self.features], frame["target_pct"])
        return model


def choose_model(ridge: float, boost: float) -> str:
    return "boost" if ridge - boost > TIE_PP else "ridge"


def predict_nonnegative(model, frame: pd.DataFrame, columns: list[str]) -> pd.Series:
    selected = frame[columns]
    if selected.empty or not np.isfinite(selected.to_numpy()).all():
        raise ValueError("Для прогноза нужны полные числовые признаки")
    return pd.Series(np.maximum(0.0, model.predict(selected)), index=frame.index)


def candidates() -> list[Candidate]:
    return [
        *(
            Candidate("ridge", HAR_FEATURES, {"alpha": alpha})
            for alpha in (0.1, 1.0, 10.0)
        ),
        *(
            Candidate(name, columns, {"max_leaf_nodes": leaves, "max_iter": rounds})
            for name, columns in (
                ("boost_close", CLOSE_FEATURES),
                ("boost_ohlc", OHLC_FEATURES),
            )
            for leaves in (7, 15)
            for rounds in (100, 200)
        ),
    ]


def prediction_rows(
    frame: pd.DataFrame,
    predictions: pd.Series,
    method: str,
    period: str,
    block: str,
    params: dict,
) -> pd.DataFrame:
    if not predictions.index.equals(frame.index):
        raise ValueError("Прогнозы не соответствуют датам факта")
    return frame[["as_of_date", "target_end", "target_pct"]].assign(
        prediction_pct=predictions,
        method=method,
        period=period,
        block=block,
        parameters=json.dumps(params, sort_keys=True),
    )


def release_id(metadata: dict) -> str:
    fingerprint = {
        key: value
        for key, value in metadata.items()
        if key not in {"model_version", "model_sha256", "report_sha256"}
    }
    return hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode()).hexdigest()[
        :16
    ]


@contextmanager
def _lock_artifacts(out: Path):
    descriptor = os.open(out, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        os.close(descriptor)


def publish(
    out: Path,
    version: str,
    model,
    metadata: dict,
    metrics: pd.DataFrame,
    experiments: pd.DataFrame,
    history: pd.DataFrame,
) -> None:
    out.mkdir(parents=True, exist_ok=True)
    with _lock_artifacts(out), tempfile.TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp) / "version"
        stage.mkdir()
        model_path = stage / "model.joblib"
        joblib.dump(model, model_path)
        metadata["model_sha256"] = hashlib.sha256(model_path.read_bytes()).hexdigest()
        for name, frame in zip(
            REPORT_NAMES, (metrics, experiments, history), strict=True
        ):
            frame.to_csv(stage / name, index=False)
        metadata["report_sha256"] = {
            name: hashlib.sha256((stage / name).read_bytes()).hexdigest()
            for name in REPORT_NAMES
        }
        (stage / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        target = out / version
        if not target.exists():
            try:
                stage.rename(target)
            except OSError:
                if not target.is_dir():
                    raise
        if stage.exists():
            stored_metadata = json.loads(
                (target / "metadata.json").read_text(encoding="utf-8")
            )
            if stored_metadata != metadata or any(
                (target / name).read_bytes() != (stage / name).read_bytes()
                for name in ("model.joblib", *REPORT_NAMES)
            ):
                raise ValueError(
                    f"Релиз {version} уже существует с другими артефактами"
                )
        work = Path(tmp)
        previous = work / "previous"
        previous.mkdir()
        for name in REPORT_NAMES:
            if (out / name).exists():
                shutil.copyfile(out / name, previous / name)
            shutil.copyfile(target / name, work / name)
        active = work / "active_model.json"
        active.write_text(
            json.dumps({"model_version": version}) + "\n", encoding="utf-8"
        )
        replaced = []
        try:
            for name in REPORT_NAMES:
                os.replace(work / name, out / name)
                replaced.append(name)
            os.replace(active, out / active.name)
        except OSError:
            for name in replaced:
                if (previous / name).exists():
                    os.replace(previous / name, out / name)
                else:
                    (out / name).unlink()
            raise


def train(snapshot: Path, out: Path, *, calendar_path: Path = DEFAULT_CLOSURES) -> dict:
    rows, source = read_snapshot(snapshot)
    if source.get("expected_calendar_supplied"):
        calendar_source = "snapshot_expected_sessions"
        calendar_sha256 = None
        calendar = None
        days = [row.trade_date.isoformat() for row in rows]
        missing = source.get("calendar_missing")
        if isinstance(missing, list):
            days.extend(day for day in missing if isinstance(day, str))
        covered_from, covered_till = min(days), max(days)
    else:
        calendar_bytes = calendar_path.read_bytes()
        calendar = parse_main_session_calendar(
            StringIO(calendar_bytes.decode("utf-8"), newline="")
        )
        calendar_source = "moex_main_sessions"
        calendar_sha256 = hashlib.sha256(calendar_bytes).hexdigest()
        start, end = calendar_coverage(calendar)
        covered_from, covered_till = str(start), str(end)
    rows = normalize_snapshot_history(rows, source, calendar=calendar)
    timeline = [(row.trade_date.isoformat(), row.segment) for row in rows]
    all_samples = build_supervised(rows)
    complete = all_samples.dropna(subset=OHLC_FEATURES)
    full = split_by_time(all_samples)
    # An identical pre-test cohort makes the feature ablation comparable.
    eligible = replace(
        full,
        train=full.train.dropna(subset=OHLC_FEATURES),
        validation=full.validation.dropna(subset=OHLC_FEATURES),
        before_test=full.before_test.dropna(subset=OHLC_FEATURES),
    )
    use_ohlc = not eligible.train.empty and len(eligible.validation) >= 3
    split = eligible if use_ohlc else full
    folds = validation_folds(split, min(3, len(split.validation)))
    records = []
    finalists: dict[str, tuple[float, Candidate]] = {}
    fold_mae: dict[tuple, list[float]] = {}

    for method, feature in BASELINES.items():
        for i, (_, evaluated) in enumerate(folds, start=1):
            records.append(
                prediction_rows(
                    evaluated,
                    evaluated[feature],
                    method,
                    "validation",
                    str(i),
                    {},
                )
            )

    for candidate in candidates():
        if candidate.name == "boost_ohlc" and not use_ohlc:
            continue
        parts = [
            prediction_rows(
                evaluated,
                predict_nonnegative(candidate.fit(fit), evaluated, candidate.features),
                candidate.name,
                "validation",
                str(i),
                candidate.params,
            )
            for i, (fit, evaluated) in enumerate(folds, start=1)
        ]
        predictions = pd.concat(parts)
        mae = score_predictions(
            predictions["target_pct"], predictions["prediction_pct"]
        )["mae_pp"]
        fold_mae[candidate.name, tuple(candidate.params.items())] = [
            score_predictions(part["target_pct"], part["prediction_pct"])["mae_pp"]
            for part in parts
        ]
        current = finalists.get(candidate.name)
        if current is None or mae < current[0]:
            finalists[candidate.name] = (mae, candidate)
        records.append(predictions)

    best_boost = min(
        (item for name, item in finalists.items() if name != "ridge"),
        key=lambda item: item[0],
    )
    chosen = finalists["ridge"]
    if choose_model(chosen[0], best_boost[0]) == "boost":
        chosen = best_boost
    validation_mae, winner = chosen
    selected_folds = {
        name: fold_mae[name, tuple(candidate.params.items())]
        for name, (_, candidate) in finalists.items()
    }
    ohlc_test = full.test.dropna(subset=OHLC_FEATURES)
    if winner.name == "boost_ohlc" and ohlc_test.empty:
        raise ValueError(
            "По валидации выбрана модель с OHLC. Для проверки и выпуска "
            "этой модели нужны строки тестового периода с полными OHLC."
        )
    fits = {
        name: eligible.before_test if name == "boost_ohlc" else full.before_test
        for name, (_, candidate) in finalists.items()
    }
    fitted = {
        name: candidate.fit(fits[name]) for name, (_, candidate) in finalists.items()
    }

    for method, feature in BASELINES.items():
        records.append(
            prediction_rows(full.test, full.test[feature], method, "test", "all", {})
        )
    for name, (_, candidate) in finalists.items():
        evaluated = ohlc_test if name == "boost_ohlc" else full.test
        if evaluated.empty:
            continue
        predictions = predict_nonnegative(fitted[name], evaluated, candidate.features)
        records.append(
            prediction_rows(
                evaluated, predictions, name, "test", "all", candidate.params
            )
        )
    experiments = pd.concat(records, ignore_index=True)

    summaries = []
    strong_threshold = float(split.train["target_pct"].quantile(0.90))
    session_ordinals = {
        pd.Timestamp(row.trade_date): index for index, row in enumerate(rows)
    }
    for (method, period, parameters), group in experiments.groupby(
        ["method", "period", "parameters"], sort=True
    ):
        slices = [("total", group)]
        if period == "validation":
            slices.extend(
                (f"fold_{key}", block) for key, block in group.groupby("block")
            )
        else:
            same_dates = group
            if use_ohlc and 0 < len(ohlc_test) < len(full.test):
                same_dates = group[group["as_of_date"].isin(ohlc_test["as_of_date"])]
                slices.append(("common_ohlc", same_dates))
            slices.extend(
                holdout_slices(same_dates, session_ordinals, strong_threshold)
            )
        for label, frame in slices:
            summaries.append(
                {
                    "method": method,
                    "period": period,
                    "slice": label,
                    "parameters": parameters,
                    **score_predictions(frame["target_pct"], frame["prediction_pct"]),
                }
            )
    metrics = pd.DataFrame(summaries)

    chosen_test = experiments[
        (experiments["period"] == "test") & (experiments["method"] == winner.name)
    ]
    test_history = chosen_test[
        ["as_of_date", "target_end", "prediction_pct", "target_pct"]
    ].copy()
    test_history["baseline_pct"] = test_history["as_of_date"].map(
        full.test.set_index("as_of_date")["rms_5"]
    )

    source_files = (
        "imoex/volatility/train.py",
        "imoex/ml/features.py",
        "imoex/ml/evaluation.py",
        "imoex/market/iss.py",
        "imoex/market/download.py",
    )
    source_hashes = {
        name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        for name in source_files
    }
    versions = {
        "python": ".".join(map(str, sys.version_info[:3])),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "sklearn": sklearn.__version__,
        "joblib": joblib.__version__,
    }
    metadata = {
        "format_version": RELEASE_FORMAT,
        "method": winner.name,
        "features": winner.features,
        "parameters": winner.params,
        "horizon": HORIZON,
        "unit": "percent_per_session",
        "prediction_floor": 0,
        "target": "sqrt(mean(square(next_5_close_to_close_percentage_returns)))",
        "validation_mae_pp": validation_mae,
        "validation_fold_mae_pp": selected_folds,
        "selection_reason": (
            "Ridge within the validation MAE tolerance"
            if winner.name == "ridge"
            else "Boosting improved validation MAE beyond the tolerance"
        ),
        "ridge_tie_pp": TIE_PP,
        "strong_threshold_pct": strong_threshold,
        "validation_start": str(VALIDATION_START.date()),
        "test_start": str(TEST_START.date()),
        "fit": summarize_part(fits[winner.name]),
        "validation": summarize_part(split.validation),
        "test": summarize_part(ohlc_test if winner.name == "boost_ohlc" else full.test),
        "complete_ohlc_examples": len(complete),
        "used_ohlc_comparison": use_ohlc,
        "eligible_test_examples": len(full.test),
        "complete_ohlc_test_examples": len(ohlc_test),
        "eligible_close_examples": len(all_samples),
        "source_sha256": source["sha256"],
        "timeline_sha256": hashlib.sha256(
            json.dumps(timeline, separators=(",", ":")).encode()
        ).hexdigest(),
        "calendar_sha256": calendar_sha256,
        "calendar_source": calendar_source,
        "calendar_coverage": {"from": covered_from, "till": covered_till},
        "source_files": source_hashes,
        "versions": versions,
    }
    version = release_id(metadata)
    metadata["model_version"] = version
    publish(
        out, version, fitted[winner.name], metadata, metrics, experiments, test_history
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=DEFAULT_SNAPSHOT)
    parser.add_argument("--artifacts", type=Path, default=DEFAULT_ARTIFACTS)
    parser.add_argument("--calendar", type=Path, default=DEFAULT_CLOSURES)
    args = parser.parse_args()
    metadata = train(args.snapshot, args.artifacts, calendar_path=args.calendar)
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
