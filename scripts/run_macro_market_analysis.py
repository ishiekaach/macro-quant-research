"""Estimate descriptive contemporaneous relationships between macro factors and ETFs."""

from pathlib import Path

import pandas as pd

from quantlab.data.fred import FredClient
from quantlab.data.market import download_prices
from quantlab.factor_model import fit_factor_model
from quantlab.macro import download_macro_series
from quantlab.macro_market import build_monthly_macro_market_panel
from quantlab.pca import fit_pca
from quantlab.visualization import (
    plot_correlation_matrix,
    plot_factor_coefficients,
    plot_pca_variance,
)


def main() -> None:
    """Build a monthly descriptive macro/asset panel and OLS factor summaries."""
    output = Path("reports/generated")
    output.mkdir(parents=True, exist_ok=True)

    tickers = ["SPY", "QQQ", "TLT", "GLD", "DBC", "UUP"]
    prices = download_prices(tickers, start="2015-01-01")
    macro = download_macro_series(FredClient(), start="2015-01-01")
    panel = build_monthly_macro_market_panel(prices, macro)
    panel.to_csv(output / "monthly_macro_market_panel.csv")
    correlations = panel.corr(min_periods=24)
    correlations.to_csv(output / "monthly_macro_asset_correlations.csv")
    plot_correlation_matrix(
        correlations, output / "monthly_macro_asset_correlations.png"
    )

    pca = fit_pca(panel[tickers], n_components=len(tickers), min_observations=24)
    pca.loadings.to_csv(output / "asset_pca_loadings.csv")
    pca.explained_variance_ratio.to_csv(output / "asset_pca_explained_variance.csv")
    pca.scores.to_csv(output / "asset_pca_scores.csv")
    plot_pca_variance(
        pca.explained_variance_ratio, output / "asset_pca_scree.png"
    )

    factor_columns = [column for column in panel.columns if column not in tickers]
    summaries = []
    for ticker in tickers:
        try:
            model = fit_factor_model(
                panel[ticker],
                panel[factor_columns],
                min_observations=24,
            )
        except ValueError as error:
            summaries.append(
                {
                    "asset": ticker,
                    "factor": None,
                    "coefficient": None,
                    "r_squared": None,
                    "observations": 0,
                    "residual_volatility": None,
                    "status": f"skipped: {error}",
                }
            )
            continue

        for factor, coefficient in model.coefficients.items():
            summaries.append(
                {
                    "asset": ticker,
                    "factor": factor,
                    "coefficient": coefficient,
                    "hac_standard_error": model.standard_errors[factor],
                    "hac_t_statistic": model.t_statistics[factor],
                    "hac_lags": model.hac_lags,
                    "r_squared": model.r_squared,
                    "observations": model.observations,
                    "residual_volatility": model.residual_volatility,
                    "status": "estimated",
                }
            )
        plot_factor_coefficients(
            model.coefficients,
            output / f"macro_factor_coefficients_{ticker}.png",
            title=f"{ticker} monthly macro factor coefficients",
        )

    pd.DataFrame(summaries).to_csv(
        output / "monthly_macro_factor_regressions.csv", index=False
    )
    print("Saved monthly macro/asset panel and descriptive OLS factor regressions.")
    print("These are contemporaneous associations, not predictive or causal estimates.")


if __name__ == "__main__":
    main()
