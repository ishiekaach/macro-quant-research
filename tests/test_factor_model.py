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


def test_factor_model_returns_newey_west_standard_errors():
    rng = np.random.default_rng(19)
    index = pd.date_range("2020-01-01", periods=250, freq="D")
    factors = pd.DataFrame(
        {
            "equity": rng.normal(0.0, 0.01, 250),
            "rates": rng.normal(0.0, 0.005, 250),
        },
        index=index,
    )
    noise = rng.normal(0.0, 0.002, 250)
    asset = 0.0002 + 1.2 * factors["equity"] - 0.4 * factors["rates"] + noise

    result = fit_factor_model(asset, factors, hac_lags=5)

    assert result.hac_lags == 5
    assert (result.standard_errors > 0).all()
    assert np.isfinite(result.t_statistics).all()
    assert result.intercept_standard_error > 0


def test_factor_model_rejects_invalid_hac_lags():
    factor = pd.DataFrame({"market": np.linspace(-0.01, 0.01, 20)})
    asset = 0.001 + 1.5 * factor["market"]

    with pytest.raises(ValueError, match="hac_lags"):
        fit_factor_model(asset, factor, min_observations=10, hac_lags=20)
