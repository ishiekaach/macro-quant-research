"""Time-series momentum signal."""
import pandas as pd


def momentum_signal(prices: pd.Series, lookback: int = 126) -> pd.Series:
    """Return long when trailing lookback return is positive, otherwise flat.

    The signal uses data available through each date. The backtest engine applies
    it with a one-observation delay to avoid same-period look-ahead.
    """
    if lookback < 1:
        raise ValueError("lookback must be positive.")
    trailing = prices / prices.shift(lookback) - 1.0
    return (trailing > 0).astype(float).where(trailing.notna())
