"""Illustrative two-asset log-price spread signal."""
import numpy as np
import pandas as pd


def spread_zscore_signal(first_price: pd.Series, second_price: pd.Series,
                         lookback: int = 60, entry_z: float = 2.0,
                         exit_z: float = 0.5) -> pd.Series:
    """Create a long/flat signal from a rolling spread z-score.

    Teaching baseline only: no hedge ratio or cointegration test is included,
    and this is not a market-neutral two-leg pairs portfolio.
    """
    if lookback < 2:
        raise ValueError("lookback must be at least 2.")
    if entry_z <= exit_z or exit_z < 0:
        raise ValueError("Require entry_z > exit_z >= 0.")
    aligned = pd.concat([first_price.rename("first"), second_price.rename("second")],
                        axis=1, join="inner").dropna()
    if (aligned <= 0).any().any():
        raise ValueError("Prices must be positive.")
    spread = np.log(aligned["first"]) - np.log(aligned["second"])
    mean = spread.rolling(lookback).mean()
    std = spread.rolling(lookback).std(ddof=1).replace(0, np.nan)
    zscore = (spread - mean) / std
    signal = pd.Series(0.0, index=aligned.index)
    position = 0.0
    for date, value in zscore.items():
        if pd.isna(value):
            signal.loc[date] = float("nan")
        else:
            if position == 0 and value < -entry_z:
                position = 1.0
            elif position == 1 and value >= -exit_z:
                position = 0.0
            signal.loc[date] = position
    return signal.reindex(first_price.index)
