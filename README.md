# Macro & Quantitative Research Lab

A Python platform for macroeconomic research, global financial-market analytics, and quantitative trading experiments. Macro-financial research is the primary focus; trading strategies are a learning module. The same data infrastructure can support healthcare-company research.

## Scope

- Retrieve market prices (equity, Treasury ETF, commodity, and dollar proxies) with yfinance.
- Retrieve macroeconomic series through the FRED observations API.
- Calculate returns, volatility, correlations, drawdowns, and performance statistics.
- Estimate multi-factor OLS sensitivities, regression fit, residual volatility, and rolling market beta.
- Explore time-series momentum, illustrative mean reversion, and transparent trend/volatility market regimes.
- Compare strategy returns, volatility, Sharpe ratio, drawdowns, and win rates across regimes; estimate regime transition probabilities.
- Backtest long/flat signals with a one-period execution lag and simple turnover costs.
- Import healthcare unicorn CSV/XLSX data without fabricating missing revenue or funding values.
- Run automated tests and GitHub Actions quality checks.

This is an educational research project, not investment advice or a live trading system.

## Setup

Requires Python 3.11+.

```bash
git clone https://github.com/ishiekaach/macro-quant-research.git
cd macro-quant-research
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
```

Market-data example:

```python
from quantlab.data.market import download_prices
from quantlab.analytics import calculate_returns, correlation_matrix

prices = download_prices(["SPY", "QQQ", "TLT", "GLD", "UUP"], start="2015-01-01")
returns = calculate_returns(prices)
print(correlation_matrix(returns, min_periods=30))

from quantlab.factor_model import fit_factor_model, rolling_beta

# Estimate QQQ's sensitivity to SPY returns using aligned daily observations.
model = fit_factor_model(returns["QQQ"], returns[["SPY"]])
print(model.coefficients, model.r_squared)
print(rolling_beta(returns["QQQ"], returns["SPY"], window=126).tail())
```

FRED example:

```python
from quantlab.data.fred import FredClient
ten_year_yield = FredClient().get_series("DGS10", start="2015-01-01")
```

Run the starter research script:

```bash
python scripts/run_market_research.py
```

The script also writes `spy_market_regimes.csv`, `spy_momentum_by_regime.csv`, and `spy_regime_transition_probabilities.csv` under `reports/generated/`. The transition matrix estimates how frequently each market state is followed by another state. Regime labels use a trailing price trend and a volatility threshold calculated only from prior observations. Strategy returns are grouped using the previous close's regime label.
```

Run tests and code-quality checks:

```bash
pytest
ruff check .
```

## Initial market universe

| Symbol | Market exposure | Instrument type |
|---|---|---|
| SPY | US large-cap equities | ETF proxy |
| QQQ | Nasdaq-100 equities | ETF proxy |
| TLT | Long-duration US Treasuries | ETF proxy |
| GLD | Gold | ETF proxy |
| DBC | Broad commodities | ETF proxy |
| UUP | US dollar | ETF proxy |

These are tradable ETF proxies, not spot FX, Treasury cash securities, or futures indices. Fees, distributions, tracking error, trading hours, and instrument construction affect interpretation.

## Backtest conventions and limitations

The engine shifts signals by one observation, so a signal calculated at close t is first applied to the next period's return. Costs are modeled as basis points per unit of absolute position change. This is a simplified baseline; it excludes market impact, bid-ask spread variation, financing, borrow, taxes, liquidity constraints, and execution slippage.

The factor-model utilities estimate historical linear sensitivities, not causal effects or stable future betas. Factor selection, overlapping observations, heteroskedasticity, autocorrelation, and regime changes can materially affect inference. Statistical significance testing and robust standard errors are not yet implemented.\n\nThe included mean-reversion signal is illustrative, not a validated pairs-trading portfolio. It does not estimate a hedge ratio or establish cointegration. A proper pairs strategy needs economic justification, statistical testing, stable hedge estimation, both portfolio legs, and out-of-sample validation.

Macroeconomic observation dates are not release dates. FRED series may be revised and published with lags. Credible historical macro research requires point-in-time vintages and release calendars to avoid look-ahead bias.

## Healthcare research use

Use `quantlab.healthcare.load_unicorn_data` to import your existing unicorn spreadsheet. Missing revenue and funding fields remain missing; no values are estimated or imputed. Preserve source URLs, source names, source dates, valuation dates, and valuation methodology. A unicorn-list join date should not automatically be interpreted as the valuation measurement date.

Example:

```python
from quantlab.healthcare import load_unicorn_data
companies = load_unicorn_data("data/raw/healthcare_unicorns.xlsx")
print(companies[["company", "valuation_usd_bn", "date_joined", "revenue_usd"]].head())
```

Suggested extra columns: `source_url`, `source_name`, `source_date`, `valuation_date`, `valuation_type`, `founding_year`, `business_model`, and `healthcare_subsector`.

## Structure

```text
src/quantlab/
  analytics.py
  healthcare.py
  data/market.py
  data/fred.py
  strategies/momentum.py
  strategies/mean_reversion.py
  backtesting/engine.py
  backtesting/performance.py
  visualization.py
tests/
scripts/
docs/
configs/
```

## Research integrity

- Record data sources and retrieval dates.
- Keep missing values missing unless a documented method justifies treatment.
- Avoid look-ahead, survivorship, and parameter-selection bias.
- Do not interpret correlation as causation.
- Historical backtest performance is not evidence of future performance.


## Event-study research

`quantlab.event_study.market_model_event_study` estimates a market-model relationship using a pre-event estimation window, then calculates expected returns, abnormal returns, and cumulative abnormal returns over a specified event window. It is designed for studying market reactions around verified macroeconomic announcements, central-bank decisions, and company events.

Event dates must exactly match trading dates in the aligned return index. Use a verified event calendar and ensure the estimation window ends before the event window. The method is descriptive, not causal: overlapping announcements, confounding news, event-date selection, and model misspecification can affect results. The starter function does not yet correct for multiple testing or produce formal significance tests.

Example:

```python
from quantlab.analytics import calculate_returns
from quantlab.data.market import download_prices
from quantlab.event_study import market_model_event_study

prices = download_prices(["SPY", "QQQ"], start="2015-01-01")
returns = calculate_returns(prices)

# Replace with a verified announcement date present in the trading index.
results = market_model_event_study(
    returns["QQQ"],
    returns["SPY"],
    event_dates=["2024-03-20"],
    event_window=(-5, 5),
)
print(results[["relative_day", "abnormal_return", "cumulative_abnormal_return"]])
```
