"""Principal component analysis for cross-asset return panels."""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PCAResult:
    """PCA loadings, explained variance, scores, and preprocessing statistics."""

    loadings: pd.DataFrame
    explained_variance: pd.Series
    explained_variance_ratio: pd.Series
    scores: pd.DataFrame
    means: pd.Series
    scales: pd.Series
    observations: int


def fit_pca(
    returns: pd.DataFrame,
    *,
    n_components: int | None = None,
    standardize: bool = True,
    min_observations: int = 30,
) -> PCAResult:
    """Fit PCA to complete return observations using a symmetric eigendecomposition.

    With standardize=True, PCA is performed on the correlation matrix so
    higher-volatility assets do not dominate solely because of their scale.
    With standardize=False, columns are centered but retain their original
    volatility scale, equivalent to covariance-based PCA.
    """
    if returns.empty or returns.shape[1] < 2:
        raise ValueError("PCA requires at least two return series.")
    if min_observations < 2:
        raise ValueError("min_observations must be at least 2.")
    components = returns.shape[1] if n_components is None else n_components
    if components < 1 or components > returns.shape[1]:
        raise ValueError("n_components must be between 1 and the number of assets.")

    clean = returns.dropna().astype(float)
    if len(clean) < min_observations:
        raise ValueError("Insufficient complete observations for PCA.")
    means = clean.mean()
    scales = clean.std(ddof=1)
    if np.isclose(scales.to_numpy(), 0.0).any():
        raise ValueError("PCA cannot include constant return series.")
    denominator = scales if standardize else pd.Series(1.0, index=clean.columns)
    transformed = (clean - means) / denominator

    covariance = np.cov(transformed.to_numpy(), rowvar=False, ddof=1)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = np.maximum(eigenvalues[order], 0.0)
    eigenvectors = eigenvectors[:, order]
    total_variance = eigenvalues.sum()
    if total_variance <= 0:
        raise ValueError("PCA input has no variance.")

    component_names = [f"PC{index + 1}" for index in range(components)]
    loadings = pd.DataFrame(
        eigenvectors[:, :components],
        index=clean.columns,
        columns=component_names,
    )
    explained = pd.Series(eigenvalues[:components], index=component_names)
    explained_ratio = explained / total_variance
    scores = pd.DataFrame(
        transformed.to_numpy() @ eigenvectors[:, :components],
        index=clean.index,
        columns=component_names,
    )

    return PCAResult(
        loadings=loadings,
        explained_variance=explained,
        explained_variance_ratio=explained_ratio,
        scores=scores,
        means=means,
        scales=denominator,
        observations=len(clean),
    )
