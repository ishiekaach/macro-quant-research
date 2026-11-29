"""Transparent, no-look-ahead market regime classification."""

import pandas as pd

from quantlab.analytics import rolling_volatility


def classify_market_regimes(
    prices: pd.Series,
    returns: pd.Series,
    *,
    trend_window: int = 126,
    volatility_window: int = 21,
    volatility_quantile: float = 0.5,
    min_history: int = 126,
) -> pd.DataFrame:
    """Classify observations by trend direction and relative volatility.

    Trend is positive when the current price is above its trailing moving
    average. Volatility is high when current realized volatility exceeds the
    selected quantile of prior realized-volatility observations. The
    expanding threshold is shifted by one row to avoid using future data.

    The output regime is known at the close of each date. When attributing
    next-period strategy returns to regimes, shift the regime series by one
    observation before grouping.
    """
    if trend_window < 1 or volatility_window < 2 or min_history < 2:
        raise ValueError("trend_window/min_history must be >= 1/2 and volatility_window >= 2.")
    if not 0 < volatility_quantile < 1:
        raise ValueError("volatility_quantile must be strictly between 0 and 1.")

    data = pd.concat(
        [prices.rename("price"), returns.rename("return")],
        axis=1,
        join="inner",
    ).sort_index()
    if data.empty:
        raise ValueError("Prices and returns have no overlapping observations.")
    if (data["price"].dropna() <= 0).any():
        raise ValueError("Prices must be strictly positive.")

    trend_average = data["price"].rolling(trend_window, min_periods=trend_window).mean()
    trend = pd.Series("negative", index=data.index, dtype="object")
    trend.loc[data["price"] > trend_average] = "positive"
    trend = trend.where(trend_average.notna())

    realized_vol = rolling_volatility(data["return"], window=volatility_window)
    prior_vol = realized_vol.shift(1)
    vol_threshold = prior_vol.expanding(min_periods=min_history).quantile(volatility_quantile)
    vol_state = pd.Series("low_volatility", index=data.index, dtype="object")
    vol_state.loc[realized_vol > vol_threshold] = "high_volatility"
    vol_state = vol_state.where(vol_threshold.notna() & realized_vol.notna())

    regimes = trend + "_" + vol_state
    return pd.DataFrame(
        {
            "trend": trend,
            "realized_volatility": realized_vol,
            "volatility_threshold": vol_threshold,
            "volatility_state": vol_state,
            "regime": regimes,
        },
        index=data.index,
    )


def performance_by_regime(
    strategy_returns: pd.Series,
    regimes_at_period_start: pd.Series,
    *,
    periods_per_year: int = 252,
) -> pd.DataFrame:
    """Summarize strategy returns by the regime known at each period's start.

    Pass regime_results['regime'].shift(1) so each return is attributed using
    information available before that return was earned.
    """
    from quantlab.analytics import annualized_return, sharpe_ratio

    if periods_per_year <= 0:
        raise ValueError("periods_per_year must be positive.")
    data = pd.concat(
        [
            strategy_returns.rename("strategy_return"),
            regimes_at_period_start.rename("regime"),
        ],
        axis=1,
        join="inner",
    ).dropna()
    if data.empty:
        raise ValueError("No overlapping strategy returns and regime labels.")

    wealth = (1.0 + data["strategy_return"]).cumprod()
    portfolio_drawdown = wealth / wealth.cummax() - 1.0
    summaries = []
    for regime, group in data.groupby("regime", sort=True):
        values = group["strategy_return"]
        volatility = values.std(ddof=1)
        summaries.append(
            {
                "regime": regime,
                "observations": len(values),
                "annualized_return": annualized_return(values, periods_per_year),
                "annualized_volatility": (
                    float(volatility * periods_per_year**0.5)
                    if len(values) >= 2
                    else float("nan")
                ),
                "sharpe_ratio": sharpe_ratio(values, periods_per_year=periods_per_year),
                "worst_portfolio_drawdown_during_regime": float(
                    portfolio_drawdown.loc[group.index].min()
                ),
                "win_rate": float((values > 0).mean()),
            }
        )
    return pd.DataFrame(summaries).set_index("regime")


def regime_transition_matrix(
    regimes: pd.Series,
    *,
    normalize: bool = True,
) -> pd.DataFrame:
    """Calculate one-step regime transitions between adjacent observations.

    Missing labels are excluded, and a transition is counted only when both
    consecutive observations have valid labels. With normalize=True, rows
    are converted to conditional transition probabilities.
    """
    labels = regimes.dropna().astype(str)
    if labels.empty:
        raise ValueError("Cannot calculate transitions without regime labels.")

    previous = regimes.shift(1)
    pairs = pd.DataFrame({"from": previous, "to": regimes}).dropna()
    states = sorted(labels.unique())
    counts = pd.crosstab(pairs["from"], pairs["to"]).reindex(
        index=states, columns=states, fill_value=0
    )
    if normalize:
        row_totals = counts.sum(axis=1).replace(0, float("nan"))
        return counts.div(row_totals, axis=0)
    return counts
