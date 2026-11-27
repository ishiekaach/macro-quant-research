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
