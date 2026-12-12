"""Retrospective comparisons, isolated from the active volatility release."""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_pinball_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from imoex.ml.evaluation import (
    LEGACY_STRONG_THRESHOLD,
    score_predictions,
    split_by_time,
    validation_folds,
)
from imoex.ml.features import (
    HAR_FEATURES,
    build_direction_features,
    build_targets,
    training_history,
)


def measure(actual, predicted, quantile=None):
    if quantile is None:
        return score_predictions(actual, predicted)
    return dict(
        rows=len(actual),
        coverage=(actual <= predicted).mean(),
        pinball=mean_pinball_loss(actual, predicted, alpha=quantile),
    )


def fit_fold(train, control, fitted=None):
    y = train.target_pct
    predictions = {
        name: control[name].to_numpy() for name in ("rms_5", "rms_20", "ewma_20")
    }
    extra = HAR_FEATURES + ["drawdown_20", "above_min_20", "rms_ratio"]
    for name, columns, iterations in [
        ("ridge", HAR_FEATURES, 1),
        ("ridge_regime", extra, 1),
        ("ridge_asymmetric", HAR_FEATURES, 12),
    ]:
        scaler = StandardScaler()
        x = scaler.fit_transform(train[columns])
        weights = np.ones(len(y))
        for _ in range(iterations):
            model = Ridge(alpha=10).fit(x, y, sample_weight=weights)
            # Twice the squared-error penalty for underestimation.
            new = np.where(y.to_numpy() > model.predict(x), 2.0, 1.0)
            if np.array_equal(new, weights):
                break
            weights = new
        if fitted is not None:
            fitted[name] = dict(
                method=name,
                columns=columns,
                pipeline=make_pipeline(scaler, model),
                floor=0.0,
            )
        predictions[name] = np.maximum(
            0, model.predict(scaler.transform(control[columns]))
        )
    for q in (0.5, 0.9):
        model = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=q,
            max_depth=2,
            max_iter=50,
            early_stopping=False,
            random_state=42,
        ).fit(train[extra], y)
        predictions[f"q{q}"] = np.maximum(0, model.predict(control[extra]))
    return control[["as_of_date", "target_end", "target_pct"]].assign(
        known_high=control.rms_20 >= train.rms_20.quantile(0.75), **predictions
    )


def experiment(out):
    rows, _ = training_history()
    frame = build_direction_features(rows).merge(
        build_targets(rows), on="as_of_date", validate="one_to_one"
    )
    frame["abs_return_1"] = frame.return_1_pct.abs()
    split = split_by_time(
        frame.dropna(
            subset=[
                *HAR_FEATURES,
                "target_pct",
                "rms_ratio",
                "drawdown_20",
                "above_min_20",
            ]
        )
    )
    validation = pd.concat([fit_fold(a, b) for a, b in validation_folds(split)])
    errors = {
        name: float((validation.target_pct - validation[name]).abs().mean())
        for name in ("ridge", "ridge_regime", "ridge_asymmetric")
    }
    winner = min(errors, key=errors.get)
    fitted = {}
    parts = {
        "validation": validation,
        "historical": fit_fold(split.before_test, split.test, fitted),
    }
    metrics = []
    for period, values in parts.items():
        strong = values.target_pct >= LEGACY_STRONG_THRESHOLD
        for label, sample in [
            ("all", values),
            ("known_high", values[values.known_high]),
            ("realized_strong", values[strong]),
            ("other", values[~strong]),
        ]:
            for method in values.columns[4:]:
                q = float(method[1:]) if method.startswith("q") else None
                if len(sample):
                    metrics.append(
                        dict(
                            period=period,
                            slice=label,
                            method=method,
                            **measure(sample.target_pct, sample[method], q),
                        )
                    )
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        dict(
            fitted[winner],
            validation_mae=errors,
            train_end=str(split.before_test.target_end.max().date()),
        ),
        out / "candidate.joblib",
    )
    pd.concat([frame.assign(period=k) for k, frame in parts.items()]).to_csv(
        out / "predictions.csv", index=False
    )
    pd.DataFrame(metrics).to_csv(out / "metrics.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    experiment(parser.parse_args().out)
