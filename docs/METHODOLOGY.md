# Methodology and limitations

## Returns and risk
Simple returns are P(t)/P(t-1)-1; log returns are ln(P(t)/P(t-1)). Compound simple returns through time. Rolling volatility uses sample standard deviation multiplied by sqrt(252) for daily data, a common convention rather than a guarantee.

## Momentum
The starter signal is long when trailing price return is positive. The engine applies it with a one-observation lag. Pre-specify lookbacks and reserve out-of-sample periods.

## Mean reversion
The example uses a rolling log-price spread and z-score. It is not a validated pairs trade: no hedge ratio or cointegration test is included. A proper study should test economic rationale, cointegration, hedge-ratio stability, structural breaks, and both portfolio legs.

## Backtesting
Costs are proportional basis points on absolute turnover. The engine excludes market impact, bid-ask spread dynamics, financing, borrow, taxes, and liquidity constraints.

## Macroeconomic data
Observation periods differ from publication dates. FRED series may be revised. Point-in-time vintages and release calendars are needed for credible historical macro trading simulations.

## Private-company data
Private valuations are sparse and irregular. A unicorn-list inclusion date is not necessarily the date of the reported valuation. Preserve source links, source dates, valuation dates, currencies, and methodology. Never infer missing revenue or funding.


## Market regimes

The baseline regime classifier combines two transparent dimensions. Trend is positive when price is above its trailing moving average; otherwise it is negative. Realized volatility is annualized from a trailing window and classified as high or low relative to a historical quantile. The quantile threshold uses only prior realized-volatility observations, with an expanding history, to avoid full-sample look-ahead.

The four resulting labels are positive/high-volatility, positive/low-volatility, negative/high-volatility, and negative/low-volatility. These are descriptive market states, not formal business-cycle labels. They should not be called economic expansions or recessions without separate macroeconomic evidence.

The classifier produces a state at each close. For strategy attribution, use the previous close's regime label for the next period's strategy return. This avoids assigning a return using information that only became available at that same period's close. Regime-specific performance can be unstable when sample sizes are small; report observation counts and avoid drawing strong conclusions from a small number of observations. The reported worst portfolio drawdown during a regime is measured from the full portfolio equity curve, not from a synthetic curve made by concatenating non-adjacent returns from that regime. The initial implementation is rule-based, not a hidden Markov model or machine-learning regime-switching model.


## Cross-asset portfolio backtesting

The cross-asset momentum strategy allocates equal weights across assets with positive trailing momentum and holds the remainder in cash. Target weights are calculated at the close and applied to the next observation. The portfolio engine measures one-way turnover as the sum of absolute changes in asset weights and applies a basis-point cost to that turnover. This is a simple long-only baseline; it does not include volatility targeting, leverage, shorting, borrow, financing, market impact, or instrument-specific liquidity constraints.

The portfolio backtester permits an incomplete initial history (for example, an ETF with a later inception date) but rejects internal missing values after the first complete observation. This avoids silently treating a multi-day price gap as a one-day return.


## Chronological holdout evaluation

The evaluation helper partitions an already generated return series into an earlier in-sample segment and a later out-of-sample segment without shuffling. It does not train or optimize strategy parameters. Use the later period only after selecting strategy rules using the earlier period, and avoid repeated parameter changes based on holdout results. The starter split is a diagnostic holdout, not a full nested walk-forward optimization procedure.

The market runner compares SPY momentum with SPY buy-and-hold and compares cross-asset momentum with an equal-weight portfolio. Baselines are essential: a strategy should not be presented as successful merely because it made money if a simpler benchmark did better for comparable risk.


## Contemporaneous macro/market panel

The monthly macro-market panel aligns ETF month-end returns with macro observations assigned to the same calendar month. It is useful for descriptive correlation and OLS sensitivity analysis, but it is not a predictive design: CPI, unemployment, and policy-rate observations are often published after their observation period. Same-month alignment therefore contains information-timing look-ahead if interpreted as a tradable signal. Use release-date-aware lags and point-in-time vintages before any predictive or strategy use. OLS coefficients describe conditional linear associations and are not causal effects.


## Principal component analysis

PCA is applied to complete monthly ETF return observations. The default standardizes each asset by its sample volatility, so the decomposition is based on the correlation matrix rather than allowing the highest-volatility asset to dominate. Loadings describe the linear combinations associated with each component, while explained-variance ratios summarize the share of sample variation captured. Component signs are arbitrary, and loadings can be unstable across samples; use rolling or out-of-sample checks before assigning economic meaning.


## Volatility-targeted momentum

The volatility-targeted strategy first selects assets with positive trailing momentum, assigns inverse-volatility weights using a trailing covariance window, and scales the portfolio toward a target annualized volatility subject to a maximum gross-exposure cap. The signal and covariance use data through the current close; the backtester applies weights from the next observation. This is a simple risk-control overlay, not a guarantee of realized volatility: covariance estimates change, gaps and jumps occur, and transaction costs and liquidity can differ materially from the model.


## Factor regression inference

OLS factor regressions report Newey-West heteroskedasticity/autocorrelation-consistent standard errors and t-statistics. The Bartlett-kernel covariance estimator uses a configurable lag length, with an automatic rule when none is supplied. Inference is sensitive to lag choice, sample size, residual dependence, and model specification; it does not establish causality. Event-study significance tests and multiple-testing corrections remain unimplemented.
