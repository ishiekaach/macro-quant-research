"""Run a basic multi-asset correlation and SPY momentum workflow."""
from pathlib import Path
from quantlab.analytics import calculate_returns, correlation_matrix
from quantlab.backtesting.engine import run_backtest
from quantlab.backtesting.performance import performance_summary
from quantlab.data.market import download_prices
from quantlab.strategies.momentum import momentum_signal
from quantlab.visualization import plot_correlation_matrix, plot_equity_curve


def main():
    """Download example data and save reproducible research outputs."""
    output = Path("reports/generated")
    output.mkdir(parents=True, exist_ok=True)
    prices = download_prices(["SPY", "QQQ", "TLT", "GLD", "DBC", "UUP"], "2015-01-01")
    returns = calculate_returns(prices)
    plot_correlation_matrix(correlation_matrix(returns), output / "asset_correlations.png")
    signal = momentum_signal(prices["SPY"], lookback=126)
    result = run_backtest(prices["SPY"], signal, transaction_cost_bps=5.0)
    plot_equity_curve(result.equity_curve, output / "spy_momentum_equity.png")
    summary = performance_summary(result.net_returns)
    (output / "spy_momentum_summary.txt").write_text(
        "\\n".join(f"{key}: {value:.6f}" for key, value in summary.items()),
        encoding="utf-8",
    )
    print(summary)


if __name__ == "__main__":
    main()
