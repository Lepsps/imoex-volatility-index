import pandas as pd
import pytest

from imoex.ml.evaluation import score_predictions, split_by_time, validation_folds


@pytest.fixture
def split():
    sessions = pd.bdate_range("2024-01-08", periods=45)
    examples = pd.DataFrame({"as_of_date": sessions[:40], "target_end": sessions[5:]})
    return split_by_time(examples, sessions[10], sessions[30])


def test_training_pool_recovers_matured_rows_after_validation_purge(split):
    assert split.train.index.tolist() == list(range(5))
    assert split.validation.index.tolist() == list(range(10, 25))
    assert split.test.index.tolist() == list(range(30, 40))
    assert split.before_test.index.tolist() == list(range(25))
    assert split.train["target_end"].max() < split.validation["as_of_date"].min()
    assert split.before_test["target_end"].max() < split.test["as_of_date"].min()


def test_validation_blocks_use_distinct_dates_and_only_matured_training_rows(split):
    folds = validation_folds(split, count=3)

    assert [block.index.tolist() for _, block in folds] == [
        list(range(10, 15)),
        list(range(15, 20)),
        list(range(20, 25)),
    ]
    assert [train.index.tolist() for train, _ in folds] == [
        list(range(5)),
        list(range(10)),
        list(range(15)),
    ]
    for train, block in folds:
        assert train["target_end"].max() < block["as_of_date"].min()


def test_scores_mae_and_signed_bias_in_percentage_points():
    dates = pd.to_datetime(["2024-01-08", "2024-01-09"])
    actual = pd.Series([1.7, 1.0], index=dates)
    predicted = pd.Series([1.2, 1.2], index=dates)

    scores = score_predictions(actual, predicted)

    assert scores["rows"] == 2
    assert scores["mae_pp"] == pytest.approx(0.35)
    assert scores["bias_pp"] == pytest.approx(-0.15)
    assert scores["rmse_pp"] == pytest.approx(0.3807886553)


@pytest.mark.parametrize(
    ("actual_dates", "predicted_dates"),
    [
        (["2024-01-08", "2024-01-09"], ["2024-01-08", "2024-01-10"]),
        (["2024-01-08", "2024-01-09"], ["2024-01-09", "2024-01-08"]),
        (["2024-01-08", "2024-01-08"], ["2024-01-08", "2024-01-08"]),
    ],
    ids=["different-sessions", "different-order", "repeated-session"],
)
def test_refuses_to_score_misaligned_or_repeated_sessions(
    actual_dates, predicted_dates
):
    actual = pd.Series([1.7, 1.0], index=pd.to_datetime(actual_dates))
    predicted = pd.Series([1.2, 1.2], index=pd.to_datetime(predicted_dates))

    with pytest.raises(ValueError):
        score_predictions(actual, predicted)
