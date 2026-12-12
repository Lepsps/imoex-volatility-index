import hashlib
import json
from pathlib import Path

from threadpoolctl import threadpool_limits

from imoex.market.download import read_snapshot, save_snapshot
from imoex.ml.features import DEFAULT_SNAPSHOT, training_history
from imoex.volatility.train import REPORT_NAMES, choose_model, train


def test_prefer_ridge_for_close_validation_scores():
    assert choose_model(0.41, 0.405) == "ridge"
    assert choose_model(0.41, 0.38) == "boost"


def test_release_id_depends_on_manual_break_when_price_csv_is_unchanged(tmp_path):
    rows, _ = read_snapshot(DEFAULT_SNAPSHOT)
    first, second = tmp_path / "first.csv", tmp_path / "second.csv"
    save_snapshot(first, rows, {"manual_breaks": ["2026-03-16"]})
    save_snapshot(second, rows, {"manual_breaks": ["2026-07-06"]})
    assert first.read_bytes() == second.read_bytes()

    left = tmp_path / "first-release"
    right = tmp_path / "second-release"
    calendar_path = Path("data/ridge_calendar.csv")
    with threadpool_limits(limits=1):
        original = train(first, left, calendar_path=calendar_path)
        changed = train(second, right, calendar_path=calendar_path)
        release = left / original["model_version"]
        names = ("metadata.json", "model.joblib", *REPORT_NAMES)
        previous = {name: (release / name).read_bytes() for name in names}
        metadata_path = first.with_suffix(".meta.json")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata_path.write_text(json.dumps(metadata, sort_keys=True), encoding="utf-8")
        repeated = train(first, left, calendar_path=calendar_path)

    assert {name: (release / name).read_bytes() for name in names} == previous
    assert original["model_version"] == repeated["model_version"]
    assert (left / "test_predictions.csv").read_bytes() != (
        right / "test_predictions.csv"
    ).read_bytes()
    assert original["model_version"] != changed["model_version"]
    assert original["timeline_sha256"] != changed["timeline_sha256"]
    from imoex.market.iss import read_main_session_calendar

    normalized, _ = training_history(
        first, calendar=read_main_session_calendar(calendar_path)
    )
    timeline = [[row.trade_date.isoformat(), row.segment] for row in normalized]
    assert (
        original["timeline_sha256"]
        == hashlib.sha256(
            json.dumps(timeline, separators=(",", ":")).encode()
        ).hexdigest()
    )
    assert original["calendar_source"] == "moex_main_sessions"
    assert original["calendar_coverage"] == {"from": "2026-12-01", "till": "2027-01-31"}
