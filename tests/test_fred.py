import pandas as pd
from quantlab.data.fred import FredClient


class FakeResponse:
    def raise_for_status(self):
        return None

    def json(self):
        return {"observations": [
            {"date": "2024-01-01", "value": "4.2"},
            {"date": "2024-02-01", "value": "."},
        ]}


class FakeSession:
    def get(self, *args, **kwargs):
        return FakeResponse()


def test_fred_missing_values_become_nan():
    series = FredClient(api_key="test", session=FakeSession()).get_series("DGS10")
    assert series.loc[pd.Timestamp("2024-01-01")] == 4.2
    assert pd.isna(series.loc[pd.Timestamp("2024-02-01")])


def test_fred_requires_api_key(monkeypatch):
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    import pytest

    with pytest.raises(ValueError, match="FRED_API_KEY"):
        FredClient(session=FakeSession()).get_series("DGS10")
