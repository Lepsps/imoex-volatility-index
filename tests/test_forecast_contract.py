import pytest

from imoex.service.forecast import predict_latest


def test_empty_history_cannot_publish_a_forecast():
    with pytest.raises(ValueError, match="23 последовательных"):
        predict_latest([], None)
