# Data sources and access

## Market prices: yfinance

The starter universe uses adjusted ETF prices retrieved through yfinance. These are proxies, not spot FX, cash Treasury securities, or futures indices. yfinance is a convenience interface, not an exchange-grade institutional feed; availability, historical adjustments, symbol coverage, and terms can change. Record retrieval dates and inspect missing observations before analysis.

## Macroeconomic data: FRED

The FRED API provides observation values and observation dates. The project uses:

| Alias | FRED series | Interpretation |
|---|---|---|
| fed_funds_rate | FEDFUNDS | Effective federal funds rate |
| treasury_2y | DGS2 | 2-year Treasury constant maturity |
| treasury_10y | DGS10 | 10-year Treasury constant maturity |
| cpi | CPIAUCSL | Consumer Price Index, all urban consumers |
| unemployment_rate | UNRATE | Civilian unemployment rate |
| trade_weighted_usd | DTWEXBGS | Broad trade-weighted US dollar index |
| vix | VIXCLS | CBOE VIX close |

A FRED observation date is not necessarily the date on which the value became public. CPI and unemployment are monthly, while yields and VIX are daily. The code retains native observation dates and does not forward-fill a mixed-frequency panel. The macro runner accepts --as-of-date YYYY-MM-DD to request the vintage visible to FRED/ALFRED for that real-time date. This helps control revisions, but a vintage date is not an intraday release timestamp. Any historical daily strategy using macro data still needs verified release calendars and a conservative availability lag. The derived ex-post real policy-rate proxy is not a market-implied real yield.

Create a FRED API key and set FRED_API_KEY in .env.

## Public company financials: SEC EDGAR

The company-facts client retrieves XBRL facts for companies with SEC filings. A manually verified CIK mapping is required; company-name matching is not automated because similarly named entities can be confused. The extraction currently covers selected US-GAAP revenue, net income, operating income, assets, and cash-equivalent tags from annual filings.

Private healthcare companies that do not file with the SEC will usually have no available companyfacts record. No missing revenue, EBITDA, cash flow, or funding values are inferred. SEC companyfacts is a latest reported facts interface, not a full point-in-time restatement database. The extraction preserves tag, unit, period end, filing date, form, CIK, and source URL. Different issuers may use different tags or accounting units, so comparisons require review.

Set SEC_USER_AGENT to an identifying application name and contact email in .env. Follow SEC fair-access guidance and avoid high request rates.

## Contemporaneous macro/market analysis

The monthly macro-market script combines month-end ETF returns with macro observations assigned to their calendar observation month and estimates OLS relationships. This is strictly descriptive. The observation month is not the release month, so same-month relationships must not be interpreted as information available to a trader at month-end. See the methodology guide before interpreting the regression outputs.

## Healthcare unicorn list

The healthcare unicorn source file should be stored locally under data/raw/, which is git-ignored. Add a verified mapping at data/reference/sec_cik_mapping.csv with columns company,cik. Never commit private datasets or API keys.
