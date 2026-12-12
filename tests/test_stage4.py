import hashlib
import json
import shutil
from pathlib import Path

import joblib
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from sklearn.dummy import DummyRegressor

from imoex.market.download import save_snapshot
from imoex.market.iss import DailyPrice
from imoex.ml.features import (
    CLOSE_FEATURES,
    DEFAULT_SNAPSHOT,
    HAR_FEATURES,
    OHLC_FEATURES,
    build_features,
    training_history,
)
from imoex.service.forecast import load_release
from imoex.volatility import train as training


@pytest.fixture(scope="module")
def active_release():
    root = training.DEFAULT_ARTIFACTS
    active = json.loads((root / "active_model.json").read_text(encoding="utf-8"))
    release = root / active["model_version"]
    metadata = json.loads((release / "metadata.json").read_text(encoding="utf-8"))
    return root, release, metadata


def test_active_release_and_convenience_artifacts_match(active_release):
    root, release, metadata = active_release
    assert metadata["model_version"] == release.name
    for name in ("metrics.csv", "test_predictions.csv", "experiment_predictions.csv"):
        assert (root / name).read_bytes() == (release / name).read_bytes()
    assert (
        metadata["model_sha256"]
        == hashlib.sha256((release / "model.joblib").read_bytes()).hexdigest()
    )
    assert (
        metadata["source_sha256"]
        == hashlib.sha256(DEFAULT_SNAPSHOT.read_bytes()).hexdigest()
    )
    assert metadata["horizon"] == 5
    assert metadata["unit"] == "percent_per_session"
    assert metadata["fit"]["last_fact"] < metadata["test"]["first_forecast"]


def test_active_test_maes_use_the_same_forecast_dates_and_facts(active_release):
    _, release, metadata = active_release
    experiments = pd.read_csv(release / "experiment_predictions.csv")
    test = experiments[experiments["period"] == "test"]
    scores = pd.read_csv(release / "metrics.csv")
    totals = scores.query("period == 'test' and slice == 'total'").set_index("method")
    history = pd.read_csv(release / "test_predictions.csv")
    common = ["as_of_date", "target_end", "target_pct"]

    expected_rows = metadata["test"]["rows"]
    assert len(history) == expected_rows
    assert history["as_of_date"].is_unique
    assert (
        set(test["method"])
        == set(totals.index)
        == {"ridge", "boost_close", "boost_ohlc", "rms_5", "rms_20"}
    )
    for method, predictions in test.groupby("method"):
        assert_frame_equal(predictions[common].reset_index(drop=True), history[common])
        expected_mae = (
            (predictions["prediction_pct"] - predictions["target_pct"]).abs().mean()
        )
        assert totals.loc[method, "rows"] == expected_rows
        assert totals.loc[method, "mae_pp"] == pytest.approx(expected_mae)
    assert test.loc[
        test["method"] == metadata["method"], "prediction_pct"
    ].tolist() == (history["prediction_pct"].tolist())
    assert test.loc[test["method"] == "rms_5", "prediction_pct"].tolist() == (
        history["baseline_pct"].tolist()
    )


def test_active_model_matches_validation_winner_and_its_settings(active_release):
    _, release, metadata = active_release
    scores = pd.read_csv(release / "metrics.csv")
    validation = scores.query("period == 'validation' and slice == 'total'")
    ridge = validation[validation["method"] == "ridge"].nsmallest(1, "mae_pp").iloc[0]
    boost = (
        validation[validation["method"].str.startswith("boost_")]
        .nsmallest(1, "mae_pp")
        .iloc[0]
    )
    winner = (
        boost if ridge["mae_pp"] - boost["mae_pp"] > metadata["ridge_tie_pp"] else ridge
    )

    assert metadata["method"] == winner["method"]
    assert metadata["parameters"] == json.loads(winner["parameters"])
    assert metadata["validation_mae_pp"] == pytest.approx(winner["mae_pp"])


@pytest.fixture
def release_inputs(active_release):
    _, release, old_metadata = active_release
    metadata = {
        key: value
        for key, value in old_metadata.items()
        if key not in {"model_version", "model_sha256", "report_sha256"}
    }
    metadata["format_version"] = 2
    version = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()[
        :16
    ]
    metadata["model_version"] = version
    names = ("metrics.csv", "experiment_predictions.csv", "test_predictions.csv")
    frames = [pd.read_csv(release / name) for name in names]
    model = joblib.load(release / "model.joblib")
    return version, model, metadata, frames


@pytest.mark.parametrize("filename", training.REPORT_NAMES)
def test_corrupt_release_csv_is_rejected_on_load_and_republish(
    tmp_path, release_inputs, filename
):
    version, model, metadata, frames = release_inputs
    training.publish(tmp_path, version, model, metadata, *frames)
    assert load_release(tmp_path).version == version
    legacy_version = "4159fe2601c8961f"
    legacy = load_release(version=legacy_version)
    shutil.copytree(
        legacy.directory,
        tmp_path / legacy_version,
        ignore=shutil.ignore_patterns(".env", ".env.*", "*.env"),
    )
    pointer = tmp_path / "active_model.json"
    previous_pointer = json.dumps({"model_version": legacy_version}).encode()
    pointer.write_bytes(previous_pointer)

    report = tmp_path / version / filename
    report.write_bytes(report.read_bytes() + b"\n")
    with pytest.raises(ValueError):
        load_release(tmp_path, version)
    with pytest.raises(ValueError):
        training.publish(tmp_path, version, model, metadata, *frames)
    assert pointer.read_bytes() == previous_pointer
    assert load_release(tmp_path).version == legacy_version
    assert set(metadata["report_sha256"]) == set(training.REPORT_NAMES)


def test_publish_failure_keeps_previous_active_release_and_retry_is_identical(
    tmp_path, monkeypatch, release_inputs
):
    legacy_version = "4159fe2601c8961f"
    legacy = load_release(version=legacy_version)
    shutil.copytree(
        legacy.directory,
        tmp_path / legacy_version,
        ignore=shutil.ignore_patterns(".env", ".env.*", "*.env"),
    )
    previous_reports = {
        name: (legacy.directory / name).read_bytes() for name in training.REPORT_NAMES
    }
    for name, content in previous_reports.items():
        (tmp_path / name).write_bytes(content)
    pointer = tmp_path / "active_model.json"
    pointer.write_text(json.dumps({"model_version": legacy_version}), encoding="utf-8")
    previous_pointer = pointer.read_bytes()
    version, model, metadata, frames = release_inputs
    revised_metrics = frames[0].copy()
    revised_metrics.loc[0, "mae_pp"] += 0.125
    frames = [revised_metrics, *frames[1:]]
    replace_file = training.os.replace

    def fail_pointer_replacement(source, destination):
        if destination == pointer:
            raise OSError("test pointer replacement failed")
        return replace_file(source, destination)

    with monkeypatch.context() as mock:
        mock.setattr(training.os, "replace", fail_pointer_replacement)
        with pytest.raises(OSError, match="test pointer replacement failed"):
            training.publish(tmp_path, version, model, metadata, *frames)
    assert pointer.read_bytes() == previous_pointer
    assert {
        name: (tmp_path / name).read_bytes() for name in training.REPORT_NAMES
    } == previous_reports
    assert load_release(tmp_path).version == legacy_version
    assert load_release(tmp_path, version).version == version

    names = ("metadata.json", "model.joblib", *training.REPORT_NAMES)
    previous_release = {
        name: (tmp_path / version / name).read_bytes() for name in names
    }
    training.publish(tmp_path, version, model, metadata, *frames)
    training.publish(tmp_path, version, model, metadata, *frames)
    assert load_release(tmp_path).version == version
    assert {
        name: (tmp_path / version / name).read_bytes() for name in names
    } == previous_release


def test_docker_context_includes_all_reports_verified_at_startup():
    ignore = (Path(__file__).resolve().parents[1] / ".dockerignore").read_text(
        encoding="utf-8"
    )
    included = {
        line for line in ignore.splitlines() if line.startswith("!artifacts/*/")
    }
    assert {f"!artifacts/*/{name}" for name in training.REPORT_NAMES} <= included


def test_saved_model_reproduces_predictions_from_multiple_history_prefixes(
    active_release,
):
    _, release, metadata = active_release
    rows, _ = training_history()
    positions = {row.trade_date: index for index, row in enumerate(rows)}
    history = pd.read_csv(release / "test_predictions.csv")
    model = joblib.load(release / "model.joblib")

    assert list(model.feature_names_in_) == metadata["features"]
    for row in history.iloc[[0, len(history) // 2, -1]].itertuples(index=False):
        day = pd.Timestamp(row.as_of_date).date()
        features = build_features(rows[: positions[day] + 1]).iloc[[-1]]
        forecast = training.predict_nonnegative(
            model, features, metadata["features"]
        ).iloc[0]
        assert forecast == pytest.approx(row.prediction_pct, rel=0, abs=1e-12)
        assert features["rms_5"].iloc[0] == pytest.approx(
            row.baseline_pct, rel=0, abs=1e-12
        )


class FixedCandidate(training.Candidate):
    def fit(self, frame):
        return DummyRegressor(strategy="constant", **self.params).fit(
            frame[self.features], frame["target_pct"]
        )


@pytest.mark.parametrize("ohlc_coverage", ["none", "before_test", "partial_test"])
def test_test_result_does_not_change_winner_when_ohlc_is_unavailable(
    tmp_path, monkeypatch, ohlc_coverage
):
    rows = []
    for segment, start, factor in (
        (0, "2023-10-02", 1.01),
        (1, "2024-03-04", 1.01),
        (2, "2025-03-03", 1.03),
    ):
        for i, day in enumerate(pd.bdate_range(start, periods=38)):
            close = 100 * factor**i
            has_ohlc = (ohlc_coverage != "none" and segment < 2) or (
                ohlc_coverage == "partial_test" and i % 2 == 0
            )
            rows.append(
                DailyPrice(
                    day.date(),
                    "SNDX",
                    3,
                    "test",
                    close if has_ohlc else None,
                    close if has_ohlc else None,
                    close if has_ohlc else None,
                    close,
                    segment,
                )
            )
    snapshot = tmp_path / "snapshot.csv"
    output = tmp_path / "release"
    save_snapshot(snapshot, rows, {"expected_calendar_supplied": True})
    if ohlc_coverage == "none":
        snapshot.with_suffix(".meta.json").write_text(
            json.dumps(
                {
                    "expected_calendar_supplied": True,
                    "sha256": hashlib.sha256(snapshot.read_bytes()).hexdigest(),
                }
            ),
            encoding="utf-8",
        )
        monkeypatch.setattr(
            training, "DEFAULT_CLOSURES", tmp_path / "absent_calendar.csv"
        )
    monkeypatch.setattr(
        training,
        "candidates",
        lambda: [
            FixedCandidate("ridge", HAR_FEATURES, {"constant": 1.0}),
            FixedCandidate("boost_close", CLOSE_FEATURES, {"constant": 3.0}),
            FixedCandidate("boost_ohlc", OHLC_FEATURES, {"constant": 3.0}),
        ],
    )

    metadata = training.train(snapshot, output)
    metrics = pd.read_csv(output / "metrics.csv")
    totals = metrics.query("period == 'test' and slice == 'total'")
    maes = totals.set_index("method")["mae_pp"]

    assert metadata["method"] == "ridge"
    assert metadata["validation_mae_pp"] == pytest.approx(0, abs=1e-10)
    assert maes["ridge"] == pytest.approx(2.0)
    assert maes["boost_close"] == pytest.approx(0, abs=1e-10)
    assert metadata["used_ohlc_comparison"] == (ohlc_coverage != "none")
    assert metadata["calendar_source"] == "snapshot_expected_sessions"
    assert metadata["calendar_coverage"] == {
        "from": rows[0].trade_date.isoformat(),
        "till": rows[-1].trade_date.isoformat(),
    }
    assert len(pd.read_csv(output / "test_predictions.csv")) == 11
    assert set(totals[totals["method"] != "boost_ohlc"]["rows"]) == {11}
    if ohlc_coverage == "partial_test":
        same_dates = metrics.query("period == 'test' and slice == 'common_ohlc'")
        assert len(same_dates) == 5
        assert set(same_dates["rows"]) == {6}
        slices = metrics.loc[
            (metrics["period"] == "test")
            & metrics["slice"].str.startswith(("year_", "strong", "stride_"))
        ]
        assert slices.groupby("slice")["method"].size().eq(5).all()
        assert slices.groupby("slice")["rows"].nunique().eq(1).all()
        assert set(slices.query("slice == 'year_2025'")["rows"]) == {6}
    else:
        assert "boost_ohlc" not in maes
