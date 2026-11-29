# Macro & Quantitative Research Lab

A reproducible Python research platform for macro-financial analysis and systematic trading experiments, developed as a portfolio project for macro-quantitative research roles.

The primary workstream is global markets and macro research. A secondary module supports healthcare-company financial research using verified public disclosures where available.

**This is an educational research platform, not investment advice or a live trading system.**

## Capabilities

- Download adjusted ETF price histories for a cross-asset proxy universe.
- Retrieve FRED macroeconomic observations while preserving native observation dates.
- Calculate returns, rolling volatility, correlations, drawdowns, and performance statistics.
- Estimate OLS factor sensitivities with Newey-West HAC standard errors, rolling beta, PCA cross-asset components, and market-model event studies.
- Classify trend/volatility market regimes and estimate regime transition probabilities.
- Backtest single-asset signals and multi-asset target weights with an execution lag and turnover costs.
- Test volatility-targeted momentum using inverse-volatility allocations and a capped gross exposure.
- Compare strategy performance across market regimes and chronological holdout periods; include buy-and-hold and equal-weight baselines.
- Build macro features: 10y-2y yield spread, CPI inflation, unemployment changes, dollar returns, and VIX changes.
- Import healthcare unicorn data and enrich verified SEC registrants with reported annual financial facts.
- Run automated tests and GitHub Actions quality checks.

## Setup

Requires Python 3.11+.

1. Clone the repository: https://github.com/ishiekaach/macro-quant-research
2. Create and activate a Python virtual environment.
3. Install development dependencies with: pip install -e ".[dev]"
4. Copy .env.example to .env.
5. Add a FRED API key and an identifying SEC user-agent with contact email to .env:

   FRED_API_KEY=your_fred_api_key  
   SEC_USER_AGENT=MacroQuantResearch/0.1 (your-email@example.com)

The project loads these values from .env when the relevant data clients are initialized. Do not commit .env.

## Run the research pipelines

Run the full pipeline (requires FRED credentials; SEC enrichment is optional):

python scripts/run_all_research.py

Add --as-of-date 2020-06-30 to request a historical FRED/ALFRED vintage, or --skip-macro to run only market research and report generation. Add --healthcare-input data/raw/healthcare_unicorns.xlsx to include SEC enrichment.

Individual commands:

- Market and strategy research: python scripts/run_market_research.py
- FRED macro data and latest-vintage feature construction: python scripts/run_macro_research.py
- Monthly descriptive macro/asset regressions: python scripts/run_macro_market_analysis.py
- Historical FRED/ALFRED vintage as of a chosen date: python scripts/run_macro_research.py --as-of-date 2020-06-30
- Build the consolidated Markdown research report: python scripts/build_research_report.py

Outputs are written to reports/generated/. The macro script preserves native frequencies and observation dates; it does not create a release-date-safe daily trading panel.

### Run research in GitHub Actions

The repository includes a remote research workflow at **Actions → live-research → Run workflow**. The default run downloads the ETF proxy universe, runs the strategy/backtest analyses, builds the Markdown report, and uploads all generated outputs as a 30-day artifact. This run does not require a FRED key.

To include macro research, add a repository Actions secret named `FRED_API_KEY`, then select `include_macro` when starting the workflow. An optional `as_of_date` requests a FRED/ALFRED historical vintage. Do not place API keys in workflow inputs or commit them to the repository.

The remote run uses live provider data, so it can fail if a data provider is unavailable or changes its response. A successful workflow confirms that the pipeline executed; it does not by itself validate the economic interpretation or robustness of the findings.

### Healthcare company enrichment

Keep the healthcare unicorn source file locally under data/raw/. Create data/reference/sec_cik_mapping.csv from the template with manually verified company,cik pairs. Then run:

python scripts/enrich_healthcare_sec.py --input data/raw/healthcare_unicorns.xlsx

The script outputs long-format annual metrics with the XBRL tag, unit, period end, filing date, form, CIK, and SEC source URL. Companies without verified CIK mappings or public filings are skipped. Missing private-company financial information is not estimated.

## Initial market universe

| Symbol | Exposure | Instrument |
|---|---|---|
| SPY | US large-cap equities | ETF proxy |
| QQQ | Nasdaq-100 equities | ETF proxy |
| TLT | Long-duration US Treasuries | ETF proxy |
| GLD | Gold | ETF proxy |
| DBC | Broad commodities | ETF proxy |
| UUP | US dollar | ETF proxy |

These are tradable ETF proxies, not spot FX, cash Treasury securities, or futures indices. Fees, distributions, tracking error, market hours, and instrument construction affect interpretation.

## Quantitative methods

| Method | Purpose | Current implementation |
|---|---|---|
| Return and risk analytics | Describe performance and risk | Simple/log returns, volatility, drawdown, Sharpe |
| OLS factor model | Estimate historical sensitivities | OLS coefficients, R-squared, residual volatility, Newey-West HAC standard errors and t-statistics |
| Rolling beta | Track changing market sensitivity | Rolling covariance / variance |
| Momentum | Test trend-following behavior | Long/flat trailing-return signal |
| Mean reversion | Explore spread deviations | Illustrative z-score; not a validated pairs trade |
| Market regimes | Compare trends and volatility states | Trailing trend plus prior-history volatility threshold |
| Event study | Describe returns around announcements | Market-model abnormal returns and CAR |
| Cross-asset momentum | Allocate among assets with positive trends | Equal-weight long-only allocation, with cash when no signal |

## Backtesting and research integrity

Signals are calculated using information available at the close and applied from the next observation. Portfolio strategies and the daily-rebalanced equal-weight benchmark charge 5 basis points on absolute weight turnover; the buy-and-hold SPY benchmark has no recurring rebalance costs. These are simplified assumptions; market impact, dynamic bid-ask spreads, financing, borrow, taxes, liquidity constraints, and execution slippage are not fully modeled.

Macro observation dates are not release dates. FRED series may be revised, and mixed-frequency observations cannot safely be forward-filled into a historical trading signal without release calendars and point-in-time vintages. The current macro feature pipeline is for exploratory analysis, not point-in-time backtesting.

The market-regime labels are descriptive price/volatility states, not economic expansions or recessions. Event-study results do not establish causality. Factor betas are historical estimates, not stable forecasts. Private-company valuations are sparse, irregular, and not comparable to daily traded market prices.

See docs/METHODOLOGY.md, docs/DATA_SOURCES.md, docs/RESEARCH_PLAN.md, and docs/PROJECT_STATUS.md.

## Development

- Run tests and coverage: pytest --cov=quantlab --cov-report=term-missing
- Check lint: ruff check .
- Check formatting: ruff format --check .

GitHub Actions runs formatting, linting, and tests on pushes and pull requests to main.

## Repository structure

src/quantlab contains analytics, factor models, event studies, macro features, regimes, healthcare ingestion, market/FRED/SEC clients, strategies, backtesting, and visualization.

scripts contains runnable market, macro, and healthcare enrichment pipelines. tests contains unit tests. docs contains methodology, data-source, and research-plan documentation. configs contains the market universe. data/reference contains mapping templates.
