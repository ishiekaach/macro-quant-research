"""Cross-sectional and time-series factor-model utilities."""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class FactorModelResult:
    """Summary of an OLS factor regression with Newey-West HAC inference."""

    coefficients: pd.Series
    intercept: float
    r_squared: float
    residual_volatility: float
    observations: int
    standard_errors: pd.Series
    t_statistics: pd.Series
    intercept_standard_error: float
    intercept_t_statistic: float
    hac_lags: int


def _newey_west_covariance(
    design: np.ndarray,
    residuals: np.ndarray,
    *,
    lags: int,
) -> np.ndarray:
    """Compute a Bartlett-kernel Newey-West sandwich covariance matrix."""
    observations, parameters = design.shape
    scores = design * residuals[:, None]
    meat = scores.T @ scores

    for lag in range(1, lags + 1):
        weight = 1.0 - lag / (lags + 1.0)
        autocovariance = scores[lag:].T @ scores[:-lag]
        meat += weight * (autocovariance + autocovariance.T)

    bread = np.linalg.pinv(design.T @ design)
    covariance = bread @ meat @ bread
    if observations > parameters:
        covariance *= observations / (observations - parameters)
    return covariance


def fit_factor_model(
    asset_returns: pd.Series,
    factor_returns: pd.DataFrame,
    *,
    min_observations: int = 30,
    hac_lags: int | None = None,
) -> FactorModelResult:
    """Fit OLS and estimate Newey-West HAC standard errors for factor betas.

    Inputs must be periodic returns on matching or alignable date indexes.
    The intercept is estimated periodic alpha. HAC inference adjusts the
    covariance estimate for heteroskedasticity and serial correlation up to
    the selected lag length. Coefficients remain descriptive, not causal.
    """
    if factor_returns.empty or factor_returns.shape[1] == 0:
        raise ValueError("At least one factor series is required.")
    if min_observations < 2:
        raise ValueError("min_observations must be at least 2.")

    data = pd.concat(
        [asset_returns.rename("asset"), factor_returns],
        axis=1,
        join="inner",
    ).dropna()
    if len(data) < max(min_observations, factor_returns.shape[1] + 2):
        raise ValueError("Insufficient overlapping observations for the model.")

    y = data["asset"].to_numpy(dtype=float)
    x = data[factor_returns.columns].to_numpy(dtype=float)
    design = np.column_stack([np.ones(len(data)), x])
    estimates, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
    if rank < design.shape[1]:
        raise ValueError("Factor matrix is rank deficient; check for collinear factors.")

    fitted = design @ estimates
    residuals = y - fitted
    total_sum_squares = float(np.sum((y - y.mean()) ** 2))
    residual_sum_squares = float(np.sum(residuals**2))
    r_squared = (
        float("nan")
        if total_sum_squares == 0
        else 1.0 - residual_sum_squares / total_sum_squares
    )
    residual_volatility = (
        float("nan")
        if len(residuals) <= design.shape[1]
        else float(np.std(residuals, ddof=design.shape[1]))
    )

    selected_lags = (
        max(0, int(4 * (len(data) / 100.0) ** (2.0 / 9.0)))
        if hac_lags is None
        else hac_lags
    )
    if selected_lags < 0 or selected_lags >= len(data):
        raise ValueError("hac_lags must be between 0 and observations - 1.")

    covariance = _newey_west_covariance(
        design,
        residuals,
        lags=selected_lags,
    )
    standard_error_values = np.sqrt(np.maximum(np.diag(covariance), 0.0))
    t_values = np.divide(
        estimates,
        standard_error_values,
        out=np.full_like(estimates, np.nan),
        where=standard_error_values > 0,
    )
    standard_errors = pd.Series(
        standard_error_values[1:],
        index=factor_returns.columns,
        dtype=float,
    )
    t_statistics = pd.Series(
        t_values[1:],
        index=factor_returns.columns,
        dtype=float,
    )

    return FactorModelResult(
        coefficients=pd.Series(estimates[1:], index=factor_returns.columns, dtype=float),
        intercept=float(estimates[0]),
        r_squared=r_squared,
        residual_volatility=residual_volatility,
        observations=len(data),
        standard_errors=standard_errors,
        t_statistics=t_statistics,
        intercept_standard_error=float(standard_error_values[0]),
        intercept_t_statistic=float(t_values[0]),
        hac_lags=selected_lags,
    )


def rolling_beta(
    asset_returns: pd.Series,
    factor_returns: pd.Series,
    *,
    window: int = 126,
    min_periods: int | None = None,
) -> pd.Series:
    """Estimate a rolling single-factor beta from periodic return observations."""
    if window < 2:
        raise ValueError("window must be at least 2.")
    required = min_periods if min_periods is not None else window
    if required < 2 or required > window:
        raise ValueError("min_periods must be between 2 and window.")

    data = pd.concat(
        [asset_returns.rename("asset"), factor_returns.rename("factor")],
        axis=1,
        join="inner",
    )
    covariance = data["asset"].rolling(window, min_periods=required).cov(data["factor"])
    variance = data["factor"].rolling(window, min_periods=required).var()
    return covariance / variance.replace(0.0, np.nan)
