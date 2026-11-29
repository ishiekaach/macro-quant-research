import numpy as np
import pandas as pd
import pytest

from quantlab.pca import fit_pca


def test_pca_loadings_are_orthonormal_and_variance_is_ordered():
    rng = np.random.default_rng(42)
    common = rng.normal(size=250)
    returns = pd.DataFrame(
        {
            "equity": common + rng.normal(scale=0.2, size=250),
            "growth": common + rng.normal(scale=0.3, size=250),
            "rates": rng.normal(size=250),
        }
    )

    result = fit_pca(returns, n_components=3)

    gram = result.loadings.to_numpy().T @ result.loadings.to_numpy()
    np.testing.assert_allclose(gram, np.eye(3), atol=1e-10)
    assert result.explained_variance_ratio.iloc[0] >= result.explained_variance_ratio.iloc[1]
    assert result.observations == 250
    assert result.scores.shape == (250, 3)


def test_pca_standardization_changes_scale_preprocessing():
    returns = pd.DataFrame(
        {
            "low_vol": [0.01, -0.01, 0.02, -0.02, 0.01, -0.01],
            "high_vol": [0.1, -0.1, 0.2, -0.2, 0.1, -0.1],
        }
    )
    standardized = fit_pca(returns, min_observations=6)
    covariance_based = fit_pca(returns, standardize=False, min_observations=6)

    assert standardized.scales["low_vol"] != 1.0
    assert covariance_based.scales["low_vol"] == 1.0


def test_pca_rejects_constant_series():
    returns = pd.DataFrame({"A": [0.01] * 10, "B": np.arange(10.0)})
    with pytest.raises(ValueError, match="constant"):
        fit_pca(returns, min_observations=5)


def test_pca_rejects_insufficient_data():
    returns = pd.DataFrame({"A": [0.01, 0.02], "B": [0.03, 0.04]})
    with pytest.raises(ValueError, match="Insufficient"):
        fit_pca(returns, min_observations=30)
