import numpy as np
import pandas as pd
import pytest

from quantlab.macro_market import build_monthly_macro_market_panel


def test_monthly_macro_market_panel_builds_asset_returns_and_macro_changes():
    index = pd.date_range("2020-01-01", periods=36, freq="D")
    prices = pd.DataFrame(
        {"SPY": np.linspace(100.0, 140.0, len(index))},
        index=index,
    )
    macro_index = pd.date_range("2020-01-01", periods=36, freq="ME")
    macro = pd.DataFrame(
        {
            "treasury_10y": np.linspace(2.0, 4.0, 36),
            "treasury_2y": np.linspace(1.0, 3.0, 36),
            "cpi": np.linspace(100.0, 120.0, 36),
            "unemployment_rate": np.linspace(4.0, 5.0, 36),
        },
        index=macro_index,
    )

    panel = build_monthly_macro_market_panel(prices, macro)

    assert "SPY" in panel
    assert "yield_curve_change_1m" in panel
    assert "cpi_yoy_pct" in panel
    assert panel.index.freqstr == "ME"


def test_monthly_macro_market_panel_rejects_non_datetime_indexes():
    prices = pd.DataFrame({"SPY": [100.0, 101.0]}, index=[0, 1])
    macro = pd.DataFrame({"cpi": [100.0, 101.0]}, index=[0, 1])
    with pytest.raises(ValueError, match="DatetimeIndex"):
        build_monthly_macro_market_panel(prices, macro)


def test_monthly_macro_market_panel_rejects_nonpositive_prices():
    index = pd.date_range("2024-01-01", periods=2)
    prices = pd.DataFrame({"SPY": [100.0, 0.0]}, index=index)
    macro = pd.DataFrame({"cpi": [100.0, 101.0]}, index=index)
    with pytest.raises(ValueError, match="positive"):
        build_monthly_macro_market_panel(prices, macro)
