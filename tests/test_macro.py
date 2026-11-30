import numpy as np
import pandas as pd
import pytest

from quantlab.macro import build_macro_features, download_macro_series, select_fred_series


class FakeFredClient:
    def get_series(
        self, series_id, start=None, end=None, realtime_start=None, realtime_end=None
    ):
        index = pd.date_range("2020-01-31", periods=15, freq="ME")
        values = np.arange(100.0, 115.0)
        self.last_vintage = (realtime_start, realtime_end)
        return pd.Series(values, index=index, name=series_id)


def test_download_macro_series_uses_aliases_and_native_dates():
    result = download_macro_series(
        FakeFredClient(),
        start="2020-01-01",
        series_map={"cpi": "CPIAUCSL", "fed_funds_rate": "FEDFUNDS"},
    )
    assert list(result.columns) == ["cpi", "fed_funds_rate"]
    assert result.index[0] == pd.Timestamp("2020-01-31")


def test_macro_features_construct_expected_transforms():
    index = pd.date_range("2019-01-31", periods=24, freq="ME")
    raw = pd.DataFrame(
        {
            "treasury_10y": np.full(24, 4.0),
            "treasury_2y": np.full(24, 3.0),
            "cpi": np.arange(100.0, 124.0),
            "fed_funds_rate": np.full(24, 5.0),
            "unemployment_rate": np.arange(4.0, 28.0),
            "trade_weighted_usd": np.arange(100.0, 124.0),
            "vix": np.arange(15.0, 39.0),
        },
        index=index,
    )
    result = build_macro_features(raw)

    assert result["yield_curve_10y_2y"].iloc[-1] == pytest.approx(1.0)
    assert result["cpi_yoy_pct"].iloc[12] == pytest.approx(12.0)
    assert result["ex_post_real_policy_rate_proxy"].notna().any()
    assert result["unemployment_change_3m"].iloc[3] == pytest.approx(3.0)


def test_macro_features_do_not_create_features_for_missing_columns():
    result = build_macro_features(pd.DataFrame({"cpi": [100.0, 101.0]}))
    assert "cpi_yoy_pct" in result
    assert "yield_curve_10y_2y" not in result
    assert result["cpi_yoy_pct"].isna().all()


def test_select_fred_series_rejects_unknown_alias():
    with pytest.raises(ValueError, match="Unknown"):
        select_fred_series(["not_a_real_series"])


def test_download_macro_series_rejects_duplicate_series_ids():
    with pytest.raises(ValueError, match="Duplicate"):
        download_macro_series(
            FakeFredClient(),
            start="2020-01-01",
            series_map={"cpi": "CPIAUCSL", "inflation": "CPIAUCSL"},
        )


def test_select_fred_series_rejects_duplicate_aliases():
    with pytest.raises(ValueError, match="unique"):
        select_fred_series(["cpi", "cpi"])


def test_download_macro_series_can_request_historical_vintage():
    client = FakeFredClient()
    download_macro_series(
        client,
        start="2020-01-01",
        as_of_date="2022-06-30",
        series_map={"cpi": "CPIAUCSL"},
    )
    assert client.last_vintage == ("2022-06-30", "2022-06-30")


def test_macro_features_calculate_monthly_transforms_on_native_observations():
    monthly_index = pd.date_range("2020-01-01", periods=30, freq="MS")
    daily_index = pd.date_range("2020-01-01", periods=900, freq="D")
    raw = pd.DataFrame(index=daily_index)
    raw["cpi"] = np.nan
    raw["fed_funds_rate"] = np.nan
    raw["unemployment_rate"] = np.nan
    raw.loc[monthly_index, "cpi"] = np.arange(100.0, 130.0)
    raw.loc[monthly_index, "fed_funds_rate"] = 5.0
    raw.loc[monthly_index, "unemployment_rate"] = np.arange(4.0, 7.0, 0.1)

    result = build_macro_features(raw)

    assert result.loc[monthly_index[12], "cpi_yoy_pct"] == pytest.approx(12.0)
    assert result.loc[monthly_index[12], "ex_post_real_policy_rate_proxy"] == pytest.approx(
        5.0 - ((112.0 / 100.0 - 1.0) * 100.0)
    )
    assert result.loc[monthly_index[3], "unemployment_change_3m"] == pytest.approx(0.3)
    assert result["cpi_yoy_pct"].notna().sum() == 18
    assert result["unemployment_change_3m"].notna().sum() == 27
