import numpy as np
import pandas as pd
import pytest

from quantlab.event_study import market_model_event_study


def test_market_model_event_study_finds_zero_abnormal_returns():
    index = pd.bdate_range("2020-01-01", periods=220)
    benchmark = pd.Series(np.sin(np.arange(220)) * 0.01, index=index)
    asset = 0.001 + 1.25 * benchmark
    event_date = index[180]

    result = market_model_event_study(
        asset,
        benchmark,
        [event_date],
        estimation_window=100,
        estimation_gap=10,
        event_window=(-2, 2),
        min_estimation_observations=60,
    )

    assert len(result) == 5
    assert result["abnormal_return"].abs().max() < 1e-10
    assert result["market_beta"].iloc[0] == pytest.approx(1.25)
    assert result["relative_day"].tolist() == [-2, -1, 0, 1, 2]


def test_event_study_rejects_event_date_not_in_data():
    index = pd.bdate_range("2020-01-01", periods=100)
    returns = pd.Series(np.zeros(100), index=index)

    with pytest.raises(ValueError, match="not in the return index"):
        market_model_event_study(returns, returns, ["2030-01-01"])


def test_event_study_requires_pre_event_history():
    index = pd.bdate_range("2020-01-01", periods=30)
    returns = pd.Series(np.linspace(-0.01, 0.01, 30), index=index)

    with pytest.raises(ValueError, match="Insufficient pre-event history"):
        market_model_event_study(
            returns,
            returns,
            [index[10]],
            estimation_window=10,
            estimation_gap=5,
            event_window=(-1, 1),
            min_estimation_observations=2,
        )
