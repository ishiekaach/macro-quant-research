import numpy as np
import pandas as pd
import pytest

from quantlab.factor_model import fit_factor_model, rolling_beta


def test_factor_model_recovers_known_beta():
    index = pd.date_range("2020-01-01", periods=100, freq="D")
    factor = pd.Series(np.linspace(-0.02, 0.02, 100), index=index, name="market")
    asset = 0.001 + 1.5 * factor

    result = fit_factor_model(
        asset,
        factor.to_frame(),
        min_observations=30,
    )

    assert result.coefficients["market"] == pytest.approx(1.5)
    assert result.intercept == pytest.approx(0.001)
    assert result.r_squared == pytest.approx(1.0)
    assert result.observations == 100


def test_factor_model_rejects_insufficient_data():
    factor = pd.DataFrame({"market": [0.01, -0.01, 0.02]})
    asset = pd.Series([0.02, -0.02, 0.04])

    with pytest.raises(ValueError, match="Insufficient"):
        fit_factor_model(asset, factor, min_observations=30)


def test_rolling_beta_recovers_known_sensitivity():
    index = pd.date_range("2020-01-01", periods=20, freq="D")
    factor = pd.Series(np.linspace(-0.02, 0.02, 20), index=index)
    asset = 2.0 * factor

    beta = rolling_beta(asset, factor, window=10)

    assert beta.iloc[-1] == pytest.approx(2.0)
