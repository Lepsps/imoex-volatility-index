import pandas as pd
import pytest

from imoex.volatility import experiment


def test_quantile_has_own_scoring_and_empirical_coverage():
    m = experiment.measure(pd.Series([1.0, 3.0]), pd.Series([2.0, 2.0]), 0.9)
    assert m["pinball"] == pytest.approx(0.5)
    assert m["coverage"] == 0.5
    assert "mae_pp" not in m
    assert (
        experiment.measure(pd.Series([1.0, 3.0]), pd.Series([2.0, 2.0]))["mae_pp"]
        == 1.0
    )


def test_saved_candidate_chosen_before_holdout_replays(tmp_path):
    import joblib
    import numpy as np

    from imoex.ml.features import build_direction_features, training_history

    experiment.experiment(tmp_path)
    saved = joblib.load(tmp_path / "candidate.joblib")
    df = pd.read_csv(tmp_path / "predictions.csv", parse_dates=["as_of_date"])
    validation = df.query("period=='validation'")
    errors = {
        k: (validation.target_pct - validation[k]).abs().mean()
        for k in ("ridge", "ridge_regime", "ridge_asymmetric")
    }
    assert saved["method"] == min(errors, key=errors.get)
    test = df.query("period=='historical'")
    frame = build_direction_features(training_history()[0])
    frame["abs_return_1"] = frame.return_1_pct.abs()
    raw = frame.set_index("as_of_date").loc[test.as_of_date, saved["columns"]]
    np.testing.assert_allclose(
        np.maximum(0, saved["pipeline"].predict(raw)), test[saved["method"]], atol=1e-12
    )
