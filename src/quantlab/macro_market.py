"""Monthly descriptive macro-financial panel construction."""

import pandas as pd


def build_monthly_macro_market_panel(
    prices: pd.DataFrame,
    macro_observations: pd.DataFrame,
) -> pd.DataFrame:
    """Align monthly ETF returns with same-calendar-month macro changes.

    This is a contemporaneous descriptive research panel only. Monthly CPI,
    unemployment, and policy-rate observations are assigned to their
    observation month, not their public release month. Do not use this panel
    for predictive backtests or trading signals without release timestamps,
    availability lags, and point-in-time vintages.
    """
    if prices.empty or macro_observations.empty:
        raise ValueError("Market prices and macro observations must be non-empty.")
    if not isinstance(prices.index, pd.DatetimeIndex) or not isinstance(
        macro_observations.index, pd.DatetimeIndex
    ):
        raise ValueError("Both inputs must have DatetimeIndex indexes.")
    if (prices.dropna() <= 0).any().any():
        raise ValueError("Prices must be strictly positive.")

    monthly_prices = prices.sort_index().resample("ME").last()
    asset_returns = monthly_prices.pct_change(fill_method=None)

    monthly_macro = macro_observations.sort_index().resample("ME").last()
    factors = pd.DataFrame(index=monthly_macro.index)

    if {"treasury_10y", "treasury_2y"}.issubset(monthly_macro.columns):
        curve = monthly_macro["treasury_10y"] - monthly_macro["treasury_2y"]
        factors["yield_curve_change_1m"] = curve.diff()
    if "treasury_10y" in monthly_macro:
        factors["treasury_10y_change_1m"] = monthly_macro["treasury_10y"].diff()
    if "treasury_2y" in monthly_macro:
        factors["treasury_2y_change_1m"] = monthly_macro["treasury_2y"].diff()
    if "fed_funds_rate" in monthly_macro:
        factors["fed_funds_change_1m"] = monthly_macro["fed_funds_rate"].diff()
    if "cpi" in monthly_macro:
        factors["cpi_yoy_pct"] = monthly_macro["cpi"].pct_change(12, fill_method=None) * 100
    if "unemployment_rate" in monthly_macro:
        factors["unemployment_change_1m"] = monthly_macro["unemployment_rate"].diff()
    if "trade_weighted_usd" in monthly_macro:
        factors["usd_return_1m_pct"] = (
            monthly_macro["trade_weighted_usd"].pct_change(fill_method=None) * 100
        )
    if "vix" in monthly_macro:
        factors["vix_change_1m"] = monthly_macro["vix"].diff()

    return pd.concat([asset_returns, factors], axis=1).sort_index()
