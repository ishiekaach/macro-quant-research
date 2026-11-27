"""Reusable financial time-series calculations."""
import numpy as np
import pandas as pd


def calculate_returns(prices: pd.DataFrame | pd.Series, log: bool = False):
    """Calculate simple or logarithmic returns from positive price levels."""
    valid = prices.stack() if isinstance(prices, pd.DataFrame) else prices
    if (valid.dropna() <= 0).any():
        raise ValueError("Prices must be strictly positive.")
    return np.log(prices / prices.shift(1)) if log else prices.pct_change(fill_method=None)


def rolling_volatility(returns: pd.Series, window: int = 21, periods_per_year: int = 252):
    """Calculate annualized rolling sample volatility."""
    if window < 2 or periods_per_year <= 0:
        raise ValueError("window must be >= 2 and periods_per_year must be positive.")
    return returns.rolling(window).std(ddof=1) * np.sqrt(periods_per_year)


def correlation_matrix(returns: pd.DataFrame, min_periods: int = 30):
    """Calculate pairwise return correlations using a minimum overlap threshold."""
    if min_periods < 1:
        raise ValueError("min_periods must be positive.")
    return returns.corr(min_periods=min_periods)


def max_drawdown(returns: pd.Series) -> float:
    """Return the minimum peak-to-trough drawdown."""
    clean = returns.dropna()
    if clean.empty:
        return float("nan")
    wealth = (1.0 + clean).cumprod()
    return float((wealth / wealth.cummax() - 1.0).min())


def annualized_return(returns: pd.Series, periods_per_year: int = 252) -> float:
    """Annualize compounded periodic returns."""
    clean = returns.dropna()
    if clean.empty or periods_per_year <= 0:
        return float("nan")
    if (clean <= -1).any():
        return -1.0
    return float((1.0 + clean).prod() ** (periods_per_year / len(clean)) - 1.0)


def sharpe_ratio(returns: pd.Series, risk_free_rate_per_period: float = 0.0,
                 periods_per_year: int = 252) -> float:
    """Calculate annualized Sharpe ratio from periodic returns."""
    excess = returns.dropna() - risk_free_rate_per_period
    volatility = excess.std(ddof=1)
    if len(excess) < 2 or volatility == 0 or periods_per_year <= 0:
        return float("nan")
    return float(excess.mean() / volatility * np.sqrt(periods_per_year))
