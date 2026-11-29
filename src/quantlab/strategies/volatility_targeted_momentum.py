"""Volatility-targeted cross-asset time-series momentum."""

import numpy as np
import pandas as pd


def volatility_targeted_momentum_weights(
    prices: pd.DataFrame,
    *,
    lookback: int = 126,
    volatility_window: int = 63,
    target_annual_volatility: float = 0.10,
    max_gross_exposure: float = 1.5,
    min_periods: int = 30,
    periods_per_year: int = 252,
) -> pd.DataFrame:
    """Combine positive momentum, inverse-volatility weights, and portfolio risk targeting.

    Signals and covariance estimates use observations available through each
    close. Apply the returned target weights from the next observation. The
    strategy is long-only, can hold cash, and caps gross exposure.
    """
    if prices.empty or len(prices.columns) < 1:
        raise ValueError("prices must contain at least one asset.")
    if lookback < 1 or volatility_window < 2:
        raise ValueError("lookback must be positive and volatility_window >= 2.")
    if not 0 < target_annual_volatility:
        raise ValueError("target_annual_volatility must be positive.")
    if max_gross_exposure <= 0 or periods_per_year <= 0:
        raise ValueError("Exposure cap and periods_per_year must be positive.")
    if min_periods < 2 or min_periods > volatility_window:
        raise ValueError("min_periods must be between 2 and volatility_window.")
    if (prices.dropna() <= 0).any().any():
        raise ValueError("Prices must be strictly positive.")

    asset_returns = prices.pct_change(fill_method=None)
    momentum = prices / prices.shift(lookback) - 1.0
    weights = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)

    for position in range(len(prices)):
        active = momentum.iloc[position].dropna()
        active_assets = active.index[active > 0].tolist()
        if not active_assets:
            continue

        start = max(0, position - volatility_window + 1)
        trailing = asset_returns.iloc[start : position + 1][active_assets].dropna()
        if len(trailing) < min_periods:
            continue

        covariance = trailing.cov()
        asset_volatility = np.sqrt(np.diag(covariance.to_numpy()) * periods_per_year)
        if not np.isfinite(asset_volatility).all() or (asset_volatility <= 0).any():
            continue

        inverse_volatility = 1.0 / asset_volatility
        base_weights = inverse_volatility / inverse_volatility.sum()
        covariance_values = covariance.to_numpy()
        estimated_portfolio_volatility = float(
            np.sqrt(base_weights @ covariance_values @ base_weights * periods_per_year)
        )
        if not np.isfinite(estimated_portfolio_volatility) or estimated_portfolio_volatility <= 0:
            continue

        leverage = min(
            target_annual_volatility / estimated_portfolio_volatility,
            max_gross_exposure,
        )
        weights.loc[weights.index[position], active_assets] = base_weights * leverage

    return weights
