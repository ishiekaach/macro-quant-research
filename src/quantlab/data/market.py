"""Market price retrieval through yfinance."""
import pandas as pd
import yfinance as yf


def download_prices(tickers: list[str], start: str, end: str | None = None) -> pd.DataFrame:
    """Download auto-adjusted daily closing prices for one or more ticker symbols."""
    if not tickers:
        raise ValueError("At least one ticker is required.")
    data = yf.download(tickers=tickers, start=start, end=end, auto_adjust=True,
                       progress=False, group_by="column", threads=True)
    if data.empty:
        raise ValueError("The market-data provider returned no observations.")
    if isinstance(data.columns, pd.MultiIndex):
        if "Close" not in data.columns.get_level_values(0):
            raise ValueError("Downloaded data does not contain Close prices.")
        prices = data["Close"]
    else:
        if "Close" not in data.columns:
            raise ValueError("Downloaded data does not contain Close prices.")
        prices = data[["Close"]].rename(columns={"Close": tickers[0]})
    if isinstance(prices, pd.Series):
        prices = prices.to_frame(name=tickers[0])
    prices.index = pd.to_datetime(prices.index)
    prices.index.name = "date"
    return prices.sort_index().astype(float)
