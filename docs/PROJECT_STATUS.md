# Project status and remaining work

## Implemented in the repository

- Adjusted ETF price retrieval and a configurable starter cross-asset universe.
- FRED observations client, API-key handling, native-frequency macro collection, and historical vintage-date requests.
- Macro feature engineering and a monthly descriptive macro/asset panel.
- Return, volatility, correlation, drawdown, Sharpe, and performance analytics.
- OLS factor regression, rolling beta, market-model event studies, and PCA.
- Rule-based market-regime classification, regime-conditioned performance, and transition probabilities.
- Single-asset long/flat backtesting and multi-asset portfolio backtesting with lagged target weights and turnover costs.
- Time-series momentum, illustrative mean reversion, equal-weight cross-asset momentum, and volatility-targeted momentum.
- Chronological holdout summaries and buy-and-hold/equal-weight benchmarks.
- Healthcare unicorn CSV/XLSX ingestion and SEC company-facts enrichment for manually verified public registrants.
- Chart generation, consolidated Markdown report generation, unit tests, and GitHub Actions checks.

## Requires local credentials or source files

- FRED pipelines require a FRED API key.
- SEC enrichment requires an identifying SEC user-agent and a manually verified company-to-CIK mapping.
- Healthcare enrichment requires the source unicorn dataset to be placed locally under data/raw/. Raw files are git-ignored.
- Market and SEC scripts require network access. CI uses mocked data for tests and does not validate live provider availability.

## Not represented as complete

- Spot FX, exchange-traded futures, options, swaps, or institutional market data feeds. Current traded-market coverage uses ETF proxies.
- Release-time-safe daily macro backtests. Historical FRED vintage dates help with revisions, but verified release calendars and conservative availability lags are still required.
- Full point-in-time SEC restatement histories or automatic matching of private companies to registrants.
- Market impact, dynamic bid-ask spreads, financing, borrow, taxes, liquidity constraints, or realistic execution simulation.
- A validated market-neutral pairs-trading strategy. The mean-reversion example is illustrative.
- Formal event-study significance tests and multiple-testing corrections. OLS factor regressions do include Newey-West HAC standard errors and t-statistics.
- Hidden Markov or machine-learning regime-switching models.

## Before presenting empirical conclusions

1. Run the relevant data scripts with valid credentials and inspect the generated metadata.
2. Check all data gaps, dates, units, ETF adjustments, and source definitions.
3. Keep strategy parameters fixed before reviewing holdout results.
4. Compare with the included buy-and-hold and equal-weight baselines.
5. Report observations, turnover, cost assumptions, and all limitations.
6. Treat contemporaneous macro regressions as descriptive, not predictive or causal.
