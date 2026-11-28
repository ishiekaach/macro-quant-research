"""Cross-sectional and time-series factor-model utilities."""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class FactorModelResult:
    """Summary of an ordinary least-squares factor regression."""

    coefficients: pd.Series
    intercept: float
    r_squared: float
    residual_volatility: float
    observations: int


def fit_factor_model(
    asset_returns: pd.Series,
    factor_returns: pd.DataFrame,
    *,
    min_observations: int = 30,
) -> FactorModelResult:
    """Fit asset returns against one or more factor-return series using OLS.

    Inputs must be periodic returns on matching or alignable date indexes.
    The intercept is the estimated periodic alpha. Coefficients are factor
    sensitivities (betas). This function does not establish causality.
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

    return FactorModelResult(
        coefficients=pd.Series(estimates[1:], index=factor_returns.columns, dtype=float),
        intercept=float(estimates[0]),
        r_squared=r_squared,
        residual_volatility=residual_volatility,
        observations=len(data),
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
