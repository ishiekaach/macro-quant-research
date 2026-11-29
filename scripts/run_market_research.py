"""Run multi-asset analytics, momentum backtests, and regime attribution."""

import json
from datetime import datetime, timezone
from pathlib import Path

from quantlab.analytics import calculate_returns, correlation_matrix
from quantlab.backtesting.engine import run_backtest
from quantlab.backtesting.performance import performance_summary
from quantlab.data.market import download_prices
from quantlab.evaluation import chronological_performance
from quantlab.regimes import (
    classify_market_regimes,
    performance_by_regime,
    regime_transition_matrix,
)
from quantlab.backtesting.portfolio import run_portfolio_backtest
from quantlab.strategies.cross_asset_momentum import cross_asset_momentum_weights
from quantlab.strategies.momentum import momentum_signal
from quantlab.strategies.volatility_targeted_momentum import (
    volatility_targeted_momentum_weights,
)
from quantlab.visualization import (
    plot_correlation_matrix,
    plot_equity_curve,
    plot_regime_timeline,
)


def main():
    """Download example data and save reproducible research outputs."""
    output = Path("reports/generated")
    output.mkdir(parents=True, exist_ok=True)
    universe = json.loads(Path("configs/market_universe.json").read_text(encoding="utf-8"))
    tickers = [item["symbol"] for item in universe["symbols"]]
    prices = download_prices(tickers, start=universe["start_date"])
    market_metadata = {
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "provider": "yfinance",
        "auto_adjusted": True,
        "start_date": universe["start_date"],
        "symbols": tickers,
        "last_observation": prices.index.max().date().isoformat(),
    }
    (output / "market_data_metadata.json").write_text(
        json.dumps(market_metadata, indent=2), encoding="utf-8"
    )
    returns = calculate_returns(prices)
    plot_correlation_matrix(correlation_matrix(returns), output / "asset_correlations.png")

    signal = momentum_signal(prices["SPY"], lookback=126)
    result = run_backtest(prices["SPY"], signal, transaction_cost_bps=5.0)
    plot_equity_curve(result.equity_curve, output / "spy_momentum_equity.png")
    summary = performance_summary(result.net_returns)
    chronological_performance(result.net_returns).to_csv(
        output / "spy_momentum_holdout.csv"
    )
    (output / "spy_momentum_summary.txt").write_text(
        "\n".join(f"{key}: {value:.6f}" for key, value in summary.items()),
        encoding="utf-8",
    )

    benchmark_signal = prices["SPY"].notna().astype(float)
    buy_hold = run_backtest(prices["SPY"], benchmark_signal, transaction_cost_bps=0.0)
    buy_hold_summary = performance_summary(buy_hold.net_returns)
    chronological_performance(buy_hold.net_returns).to_csv(
        output / "spy_buy_hold_holdout.csv"
    )
    (output / "spy_buy_hold_summary.txt").write_text(
        "\n".join(f"{key}: {value:.6f}" for key, value in buy_hold_summary.items()),
        encoding="utf-8",
    )

    regimes = classify_market_regimes(
        prices["SPY"],
        returns["SPY"],
        trend_window=126,
        volatility_window=21,
        volatility_quantile=0.5,
        min_history=126,
    )
    regimes.to_csv(output / "spy_market_regimes.csv")
    plot_regime_timeline(
        prices["SPY"], regimes["regime"], output / "spy_market_regime_timeline.png"
    )
    regime_summary = performance_by_regime(
        result.net_returns,
        regimes["regime"].shift(1),
    )
    regime_summary.to_csv(output / "spy_momentum_by_regime.csv")
    transition_matrix = regime_transition_matrix(regimes["regime"])
    transition_matrix.to_csv(output / "spy_regime_transition_probabilities.csv")

    print("Overall momentum performance:")
    print(summary)
    print("\nSPY buy-and-hold benchmark:")
    print(buy_hold_summary)
    print("\nMomentum performance by market regime:")
    print(regime_summary)
    print("\nRegime transition probabilities:")
    print(transition_matrix)

    equal_weights = prices.copy()
    equal_weights.loc[:, :] = 1.0 / len(prices.columns)
    equal_weight_result = run_portfolio_backtest(
        prices, equal_weights, transaction_cost_bps=0.0
    )
    equal_weight_summary = performance_summary(equal_weight_result.net_returns)
    chronological_performance(equal_weight_result.net_returns).to_csv(
        output / "equal_weight_portfolio_holdout.csv"
    )
    (output / "equal_weight_portfolio_summary.txt").write_text(
        "\n".join(f"{key}: {value:.6f}" for key, value in equal_weight_summary.items()),
        encoding="utf-8",
    )
    risk_targeted_weights = volatility_targeted_momentum_weights(
        prices,
        lookback=126,
        volatility_window=63,
        target_annual_volatility=0.10,
        max_gross_exposure=1.5,
    )
    risk_targeted_result = run_portfolio_backtest(
        prices,
        risk_targeted_weights,
        transaction_cost_bps=5.0,
        max_gross_exposure=1.5,
    )
    risk_targeted_weights.to_csv(
        output / "volatility_targeted_momentum_weights.csv"
    )
    risk_targeted_result.net_returns.to_csv(
        output / "volatility_targeted_momentum_returns.csv"
    )
    plot_equity_curve(
        risk_targeted_result.equity_curve,
        output / "volatility_targeted_momentum_equity.png",
    )
    risk_targeted_summary = performance_summary(risk_targeted_result.net_returns)
    chronological_performance(risk_targeted_result.net_returns).to_csv(
        output / "volatility_targeted_momentum_holdout.csv"
    )
    (output / "volatility_targeted_momentum_summary.txt").write_text(
        "\n".join(
            f"{key}: {value:.6f}" for key, value in risk_targeted_summary.items()
        ),
        encoding="utf-8",
    )
    portfolio_weights = cross_asset_momentum_weights(
        prices, lookback=126, max_gross_exposure=1.0
    )
    portfolio_result = run_portfolio_backtest(
        prices, portfolio_weights, transaction_cost_bps=5.0
    )
    portfolio_weights.to_csv(output / "cross_asset_momentum_target_weights.csv")
    portfolio_result.net_returns.to_csv(output / "cross_asset_momentum_returns.csv")
    plot_equity_curve(
        portfolio_result.equity_curve,
        output / "cross_asset_momentum_equity.png",
    )
    portfolio_summary = performance_summary(portfolio_result.net_returns)
    chronological_performance(portfolio_result.net_returns).to_csv(
        output / "cross_asset_momentum_holdout.csv"
    )
    (output / "cross_asset_momentum_summary.txt").write_text(
        "\n".join(f"{key}: {value:.6f}" for key, value in portfolio_summary.items()),
        encoding="utf-8",
    )
    print("\nCross-asset momentum performance:")
    print(portfolio_summary)


if __name__ == "__main__":
    main()
