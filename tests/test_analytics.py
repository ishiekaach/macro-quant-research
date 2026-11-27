import numpy as np
import pandas as pd
import pytest
from quantlab.analytics import calculate_returns, max_drawdown, rolling_volatility, sharpe_ratio


def test_simple_returns():
    result = calculate_returns(pd.Series([100.0, 110.0, 99.0]))
    assert result.iloc[1] == pytest.approx(.10)
    assert result.iloc[2] == pytest.approx(-.10)


def test_log_returns():
    result = calculate_returns(pd.Series([100.0, 110.0]), log=True)
    assert result.iloc[1] == pytest.approx(np.log(1.1))


def test_non_positive_prices_rejected():
    with pytest.raises(ValueError):
        calculate_returns(pd.Series([10.0, 0.0]))


def test_max_drawdown():
    assert max_drawdown(pd.Series([.10, -.20, .05])) == pytest.approx(-.20)


def test_rolling_volatility():
    result = rolling_volatility(pd.Series([.01, -.01, .02, 0, .01]), window=3)
    assert result.notna().any()


def test_constant_return_sharpe_is_nan():
    assert np.isnan(sharpe_ratio(pd.Series([.01, .01, .01])))
