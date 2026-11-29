# Research plan

## Primary question

How do simple systematic strategies behave across cross-asset market conditions, and which macro-financial variables are associated with changes in asset returns and risk?

## Workstreams

1. Data pipeline: adjusted ETF price history and native-frequency FRED observations.
2. Descriptive market analysis: returns, annualized volatility, correlations, drawdowns, and cross-asset factor sensitivities.
3. Macro feature construction: yield-curve slope, CPI inflation, unemployment changes, USD moves, and VIX changes.
4. Systematic strategy research: single-asset momentum, illustrative mean reversion, and equal-weight cross-asset time-series momentum.
5. Risk and validation: lagged signals, turnover costs, regime attribution, event studies, chronological holdout, and sensitivity checks.
6. Healthcare company intelligence: preserve the unicorn list and enrich only verified public filers through SEC XBRL data.

## Planned final outputs

- Reproducible CSV datasets and charts under reports/generated/.
- A concise research report with methods, results, caveats, and follow-up questions.
- Tested, documented Python package modules and scripts.
- A data dictionary and clear setup instructions.

## Validation principles

- Never use future observations to calculate a historical signal or threshold.
- Separate signal timestamp from execution timestamp.
- Keep train/validation/test periods chronological.
- Report transaction-cost assumptions and turnover.
- Compare with simple baselines such as buy-and-hold and equal-weight exposure.
- Do not select parameters solely on full-sample performance.
- Distinguish descriptive association from causal macroeconomic claims.
