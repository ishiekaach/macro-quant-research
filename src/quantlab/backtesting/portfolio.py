"""Multi-asset portfolio backtesting with lagged target weights."""

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class PortfolioBacktestResult:
    """Aligned portfolio weights, returns, costs, and equity."""

    weights: pd.DataFrame
    gross_returns: pd.Series
    turnover: pd.Series
    costs: pd.Series
    net_returns: pd.Series
    equity_curve: pd.Series


def run_portfolio_backtest(
    prices: pd.DataFrame,
    target_weights: pd.DataFrame,
    *,
    transaction_cost_bps: float = 5.0,
    max_gross_exposure: float = 1.0,
) -> PortfolioBacktestResult:
    """Backtest long-only or long/short target weights with a one-row execution lag.

    Target weights are interpreted as weights known at the close and are
    applied to the next observation's returns. Transaction costs are charged
    on one-way turnover, defined as the sum of absolute weight changes.
    """
    if transaction_cost_bps < 0:
        raise ValueError("transaction_cost_bps cannot be negative.")
    if max_gross_exposure <= 0:
        raise ValueError("max_gross_exposure must be positive.")
    if prices.empty or target_weights.empty:
        raise ValueError("Prices and target weights must be non-empty.")
    if not prices.columns.is_unique or not target_weights.columns.is_unique:
        raise ValueError("Asset columns must be unique.")
    missing = set(target_weights.columns).difference(prices.columns)
    if missing:
        raise ValueError(f"Target weights contain unknown assets: {sorted(missing)}")

    common = prices.index.intersection(target_weights.index).sort_values()
    data_prices = prices.loc[common, target_weights.columns].astype(float)
    weights = target_weights.loc[common].astype(float)
    combined = pd.concat(
        [data_prices.add_prefix("price_"), weights.add_prefix("weight_")], axis=1
    )
    complete = combined.notna().all(axis=1)
    if not complete.any():
        raise ValueError("Prices and weights have no complete overlapping observations.")
    first_complete = complete[complete].index[0]
    combined = combined.loc[first_complete:]
    if combined.isna().any().any():
        raise ValueError(
            "Missing values after the first complete observation; align or clean the input data."
        )

    price_frame = combined[[f"price_{asset}" for asset in target_weights.columns]]
    price_frame.columns = target_weights.columns
    weight_frame = combined[[f"weight_{asset}" for asset in target_weights.columns]]
    weight_frame.columns = target_weights.columns
    if (price_frame <= 0).any().any():
        raise ValueError("Prices must be strictly positive.")
    if (weight_frame.abs().sum(axis=1) > max_gross_exposure + 1e-9).any():
        raise ValueError("Target weights exceed max_gross_exposure.")

    asset_returns = price_frame.pct_change(fill_method=None).fillna(0.0)
    applied_weights = weight_frame.shift(1).fillna(0.0)
    gross_returns = (applied_weights * asset_returns).sum(axis=1)
    turnover = applied_weights.diff().abs().sum(axis=1)
    if len(turnover):
        turnover.iloc[0] = applied_weights.iloc[0].abs().sum()
    costs = turnover * transaction_cost_bps / 10_000.0
    net_returns = gross_returns - costs
    equity_curve = (1.0 + net_returns).cumprod()

    return PortfolioBacktestResult(
        weights=applied_weights,
        gross_returns=gross_returns,
        turnover=turnover,
        costs=costs,
        net_returns=net_returns,
        equity_curve=equity_curve,
    )
