"""Backtest performance summary."""
import pandas as pd
from quantlab.analytics import annualized_return, max_drawdown, sharpe_ratio


def performance_summary(returns: pd.Series, periods_per_year: int = 252) -> dict[str, float]:
    """Summarize annualized return, volatility, Sharpe, drawdown, and total return."""
    clean = returns.dropna()
    if clean.empty:
        raise ValueError("Cannot summarize an empty return series.")
    volatility = float(clean.std(ddof=1) * periods_per_year**0.5)
    return {
        "annualized_return": annualized_return(clean, periods_per_year),
        "annualized_volatility": volatility,
        "sharpe_ratio": sharpe_ratio(clean, periods_per_year=periods_per_year),
        "max_drawdown": max_drawdown(clean),
        "total_return": float((1.0 + clean).prod() - 1.0),
        "observations": float(len(clean)),
    }
