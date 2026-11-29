"""Estimate descriptive contemporaneous relationships between macro factors and ETFs."""

from pathlib import Path

import pandas as pd

from quantlab.data.fred import FredClient
from quantlab.data.market import download_prices
from quantlab.factor_model import fit_factor_model
from quantlab.macro import download_macro_series
from quantlab.macro_market import build_monthly_macro_market_panel
from quantlab.visualization import plot_correlation_matrix, plot_factor_coefficients


def main() -> None:
    """Build a monthly descriptive macro/asset panel and OLS factor summaries."""
    output = Path("reports/generated")
    output.mkdir(parents=True, exist_ok=True)

    tickers = ["SPY", "QQQ", "TLT", "GLD", "DBC", "UUP"]
    prices = download_prices(tickers, start="2015-01-01")
    macro = download_macro_series(FredClient(), start="2015-01-01")
    panel = build_monthly_macro_market_panel(prices, macro)
    panel.to_csv(output / "monthly_macro_market_panel.csv")
    panel.corr(min_periods=24).to_csv(output / "monthly_macro_market_correlations.csv")

    factor_columns = [column for column in panel.columns if column not in tickers]
    summaries = []
    for ticker in tickers:
        model = fit_factor_model(
            panel[ticker],
            panel[factor_columns],
            min_observations=24,
        )
        for factor, coefficient in model.coefficients.items():
            summaries.append(
                {
                    "asset": ticker,
                    "factor": factor,
                    "coefficient": coefficient,
                    "r_squared": model.r_squared,
                    "observations": model.observations,
                    "residual_volatility": model.residual_volatility,
                }
            )
    pd.DataFrame(summaries).to_csv(
        output / "monthly_macro_factor_regressions.csv", index=False
    )
    for ticker in tickers:
        asset_coefficients = pd.Series(
            {
                row["factor"]: row["coefficient"]
                for row in summaries
                if row["asset"] == ticker
            }
        )
        if not asset_coefficients.empty:
            plot_factor_coefficients(
                asset_coefficients,
                output / f"macro_factor_coefficients_{ticker}.png",
                title=f"{ticker} monthly macro factor coefficients",
            )
    print("Saved monthly macro/asset panel and descriptive OLS factor regressions.")
    print("These are contemporaneous associations, not predictive or causal estimates.")


if __name__ == "__main__":
    main()
