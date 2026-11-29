"""Cross-asset time-series momentum allocation."""

import pandas as pd


def cross_asset_momentum_weights(
    prices: pd.DataFrame,
    *,
    lookback: int = 126,
    max_gross_exposure: float = 1.0,
    minimum_assets: int = 1,
) -> pd.DataFrame:
    """Allocate equal weights to assets with positive trailing momentum.

    The signal is long-only and holds cash when no assets have positive
    momentum. Weights are computed at each close; the portfolio backtester
    applies them from the next observation. This is a transparent baseline,
    not a volatility-targeted or optimized allocation.
    """
    if lookback < 1:
        raise ValueError("lookback must be positive.")
    if max_gross_exposure <= 0:
        raise ValueError("max_gross_exposure must be positive.")
    if minimum_assets < 1:
        raise ValueError("minimum_assets must be positive.")
    if prices.empty or len(prices.columns) == 0:
        raise ValueError("prices must contain at least one asset.")
    if (prices.dropna() <= 0).any().any():
        raise ValueError("Prices must be strictly positive.")

    momentum = prices / prices.shift(lookback) - 1.0
    active = momentum.gt(0)
    active_count = active.sum(axis=1)
    weights = active.div(active_count.replace(0, float("nan")), axis=0)
    weights = weights.where(active_count.ge(minimum_assets), 0.0)
    weights = weights.fillna(0.0) * max_gross_exposure
    weights.columns.name = "asset"
    return weights
