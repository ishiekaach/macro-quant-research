import pandas as pd
import pytest
from quantlab.backtesting.engine import run_backtest


def test_signal_is_lagged():
    dates = pd.date_range("2024-01-01", periods=3)
    prices = pd.Series([100.0, 110.0, 121.0], index=dates)
    signal = pd.Series([1.0, 1.0, 0.0], index=dates)
    result = run_backtest(prices, signal, transaction_cost_bps=0)
    assert result.positions.tolist() == [0.0, 1.0, 1.0]
    assert result.net_returns.iloc[1] == pytest.approx(.10)


def test_costs_reduce_pnl():
    dates = pd.date_range("2024-01-01", periods=3)
    prices = pd.Series([100.0, 110.0, 121.0], index=dates)
    signal = pd.Series([1.0, 1.0, 1.0], index=dates)
    result = run_backtest(prices, signal, transaction_cost_bps=10)
    assert result.costs.sum() > 0
    assert result.net_returns.sum() < result.gross_returns.sum()


def test_backtest_rejects_internal_price_gaps():
    dates = pd.date_range("2024-01-01", periods=4)
    prices = pd.Series([100.0, 101.0, float("nan"), 103.0], index=dates)
    signal = pd.Series([1.0, 1.0, 1.0, 1.0], index=dates)

    with pytest.raises(ValueError, match="missing values"):
        run_backtest(prices, signal)
