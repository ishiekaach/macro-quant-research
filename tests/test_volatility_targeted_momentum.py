import numpy as np
import pandas as pd
import pytest

from quantlab.strategies.volatility_targeted_momentum import (
    volatility_targeted_momentum_weights,
)


def test_volatility_targeted_momentum_respects_gross_exposure_cap():
    rng = np.random.default_rng(12)
    returns = pd.DataFrame(
        {
            "low_vol": rng.normal(0.001, 0.004, 220),
            "high_vol": rng.normal(0.001, 0.02, 220),
        }
    )
    prices = 100.0 * (1.0 + returns).cumprod()
    weights = volatility_targeted_momentum_weights(
        prices,
        lookback=40,
        volatility_window=30,
        min_periods=20,
        max_gross_exposure=1.2,
    )

    assert (weights.sum(axis=1) <= 1.2 + 1e-9).all()
    assert (weights >= 0).all().all()


def test_volatility_targeted_momentum_does_not_use_future_prices():
    rng = np.random.default_rng(7)
    returns = pd.DataFrame(
        {
            "A": rng.normal(0.001, 0.01, 160),
            "B": rng.normal(0.001, 0.015, 160),
        }
    )
    prices = 100.0 * (1.0 + returns).cumprod()
    changed = prices.copy()
    changed.iloc[120:] = changed.iloc[120:] * 5.0

    first = volatility_targeted_momentum_weights(
        prices, lookback=30, volatility_window=25, min_periods=15
    )
    second = volatility_targeted_momentum_weights(
        changed, lookback=30, volatility_window=25, min_periods=15
    )

    pd.testing.assert_frame_equal(first.iloc[:120], second.iloc[:120])


def test_volatility_targeted_momentum_validates_parameters():
    prices = pd.DataFrame({"A": [100.0, 101.0, 102.0]})
    with pytest.raises(ValueError, match="target_annual_volatility"):
        volatility_targeted_momentum_weights(
            prices, target_annual_volatility=0.0
        )
