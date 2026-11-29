import pandas as pd
import pytest
import yfinance as yf

from quantlab.data.market import download_prices


def test_download_prices_handles_multi_ticker_multiindex(monkeypatch):
    index = pd.date_range("2024-01-01", periods=2)
    columns = pd.MultiIndex.from_tuples([("Close", "AAA"), ("Close", "BBB")])
    data = pd.DataFrame([[10.0, 20.0], [11.0, 21.0]], index=index, columns=columns)
    monkeypatch.setattr(yf, "download", lambda **kwargs: data)

    result = download_prices(["AAA", "BBB"], start="2024-01-01")

    assert list(result.columns) == ["AAA", "BBB"]
    assert result.iloc[-1].tolist() == [11.0, 21.0]


def test_download_prices_handles_single_ticker_flat_columns(monkeypatch):
    index = pd.date_range("2024-01-01", periods=2)
    data = pd.DataFrame({"Close": [10.0, 11.0]}, index=index)
    monkeypatch.setattr(yf, "download", lambda **kwargs: data)

    result = download_prices(["AAA"], start="2024-01-01")

    assert list(result.columns) == ["AAA"]
    assert result["AAA"].tolist() == [10.0, 11.0]


def test_download_prices_rejects_empty_provider_response(monkeypatch):
    monkeypatch.setattr(yf, "download", lambda **kwargs: pd.DataFrame())

    with pytest.raises(ValueError, match="no observations"):
        download_prices(["AAA"], start="2024-01-01")
