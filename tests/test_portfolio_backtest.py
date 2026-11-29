import numpy as np
import pandas as pd
import pytest

from quantlab.backtesting.portfolio import run_portfolio_backtest
from quantlab.strategies.cross_asset_momentum import cross_asset_momentum_weights


def test_cross_asset_momentum_equal_weights_positive_assets():
    index = pd.date_range("2020-01-01", periods=5)
    prices = pd.DataFrame(
        {"A": [100, 101, 102, 103, 104], "B": [100, 99, 98, 97, 96]},
        index=index,
    )
    weights = cross_asset_momentum_weights(prices, lookback=2)

    assert weights.iloc[-1]["A"] == pytest.approx(1.0)
    assert weights.iloc[-1]["B"] == pytest.approx(0.0)
    assert weights.iloc[0].sum() == 0.0


def test_portfolio_backtest_lags_weights_and_charges_turnover_cost():
    index = pd.date_range("2024-01-01", periods=3)
    prices = pd.DataFrame({"A": [100.0, 110.0, 121.0]}, index=index)
    weights = pd.DataFrame({"A": [1.0, 1.0, 0.0]}, index=index)

    result = run_portfolio_backtest(prices, weights, transaction_cost_bps=10)

    assert result.weights["A"].tolist() == [0.0, 1.0, 1.0]
    assert result.gross_returns.iloc[1] == pytest.approx(0.10)
    assert result.costs.iloc[1] == pytest.approx(0.001)
    assert result.net_returns.iloc[1] == pytest.approx(0.099)


def test_portfolio_backtest_rejects_excess_gross_exposure():
    index = pd.date_range("2024-01-01", periods=2)
    prices = pd.DataFrame({"A": [100.0, 101.0], "B": [100.0, 102.0]}, index=index)
    weights = pd.DataFrame({"A": [0.8, 0.8], "B": [0.8, 0.8]}, index=index)

    with pytest.raises(ValueError, match="exceed"):
        run_portfolio_backtest(prices, weights)


def test_portfolio_backtest_rejects_internal_missing_prices():
    index = pd.date_range("2024-01-01", periods=3)
    prices = pd.DataFrame({"A": [100.0, np.nan, 102.0]}, index=index)
    weights = pd.DataFrame({"A": [1.0, 1.0, 1.0]}, index=index)

    with pytest.raises(ValueError, match="Missing values"):
        run_portfolio_backtest(prices, weights)
