import pandas as pd
from quantlab.strategies.momentum import momentum_signal
from quantlab.strategies.mean_reversion import spread_zscore_signal


def test_momentum_signal():
    prices = pd.Series([100, 101, 102, 103, 104, 105], dtype=float)
    assert momentum_signal(prices, lookback=2).iloc[-1] == 1.0


def test_spread_signal_keeps_index():
    index = pd.date_range("2020-01-01", periods=100)
    first = pd.Series(range(100, 200), index=index, dtype=float)
    second = pd.Series(range(100, 200), index=index, dtype=float)
    signal = spread_zscore_signal(first, second, lookback=20)
    assert signal.index.equals(first.index)
