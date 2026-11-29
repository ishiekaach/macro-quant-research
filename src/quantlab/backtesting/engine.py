"""Simple single-asset long/flat backtesting engine."""
from dataclasses import dataclass
import pandas as pd


@dataclass(frozen=True)
class BacktestResult:
    """Aligned outputs from a backtest."""
    positions: pd.Series
    gross_returns: pd.Series
    costs: pd.Series
    net_returns: pd.Series
    equity_curve: pd.Series


def run_backtest(prices: pd.Series, signal: pd.Series,
                 transaction_cost_bps: float = 5.0) -> BacktestResult:
    """Apply signals with a one-row lag and charge costs on absolute turnover.

    Transaction costs are proportional basis points per unit of position change.
    This baseline excludes market impact, spread dynamics, financing, borrow, and taxes.
    """
    if transaction_cost_bps < 0:
        raise ValueError("transaction_cost_bps cannot be negative.")
    data = pd.concat([prices.rename("price"), signal.rename("signal")],
                     axis=1, join="inner").sort_index()
    if data.empty:
        raise ValueError("Prices and signal have no overlapping observations.")
    valid_prices = data["price"].notna()
    if not valid_prices.any():
        raise ValueError("Price series contains no valid observations.")
    first_valid = valid_prices[valid_prices].index[0]
    data = data.loc[first_valid:]
    if data["price"].isna().any():
        raise ValueError("Price series contains missing values after its first valid observation.")
    if (data["price"] <= 0).any():
        raise ValueError("Prices must be strictly positive.")
    asset_returns = data["price"].pct_change(fill_method=None).fillna(0.0)
    positions = data["signal"].shift(1).fillna(0.0).clip(0.0, 1.0)
    gross = positions * asset_returns
    turnover = positions.diff().abs()
    if len(turnover):
        turnover.iloc[0] = abs(positions.iloc[0])
    costs = turnover.fillna(0.0) * transaction_cost_bps / 10_000.0
    net = gross - costs
    return BacktestResult(positions, gross, costs, net, (1.0 + net).cumprod())
