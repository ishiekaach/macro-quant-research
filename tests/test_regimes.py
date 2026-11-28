import numpy as np
import pandas as pd
import pytest

from quantlab.regimes import classify_market_regimes, performance_by_regime


def test_regime_classifier_uses_only_prior_volatility_for_threshold():
    index = pd.bdate_range("2020-01-01", periods=180)
    returns = pd.Series(np.sin(np.arange(180)) * 0.005, index=index)
    prices = 100 * (1 + returns).cumprod()

    result = classify_market_regimes(
        prices,
        returns,
        trend_window=20,
        volatility_window=10,
        min_history=30,
    )

    expected_threshold = (
        result["realized_volatility"].shift(1).expanding(min_periods=30).quantile(0.5)
    )
    pd.testing.assert_series_equal(result["volatility_threshold"], expected_threshold)
    assert result["regime"].notna().any()
    assert set(result["trend"].dropna().unique()).issubset({"positive", "negative"})
    assert set(result["volatility_state"].dropna().unique()).issubset(
        {"low_volatility", "high_volatility"}
    )


def test_regime_classifier_rejects_invalid_quantile():
    index = pd.bdate_range("2020-01-01", periods=50)
    returns = pd.Series(np.full(50, 0.001), index=index)
    prices = 100 * (1 + returns).cumprod()

    with pytest.raises(ValueError, match="quantile"):
        classify_market_regimes(prices, returns, volatility_quantile=1.0)


def test_performance_by_regime_uses_supplied_start_of_period_labels():
    index = pd.bdate_range("2020-01-01", periods=6)
    returns = pd.Series([0.01, -0.02, 0.03, 0.01, -0.01, 0.02], index=index)
    regimes = pd.Series(["risk_on", "risk_on", "risk_off", "risk_off", "risk_on", "risk_on"], index=index)

    result = performance_by_regime(returns, regimes)

    assert result.loc["risk_on", "observations"] == 4
    assert result.loc["risk_off", "observations"] == 2
    assert "sharpe_ratio" in result.columns


def test_performance_by_regime_rejects_empty_overlap():
    returns = pd.Series([0.01], index=pd.to_datetime(["2020-01-01"]))
    regimes = pd.Series(["risk_on"], index=pd.to_datetime(["2021-01-01"]))

    with pytest.raises(ValueError, match="No overlapping"):
        performance_by_regime(returns, regimes)
