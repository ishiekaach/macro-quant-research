"""Chronological holdout evaluation for return series."""

import pandas as pd

from quantlab.backtesting.performance import performance_summary


def chronological_performance(
    returns: pd.Series,
    *,
    train_fraction: float = 0.7,
    periods_per_year: int = 252,
) -> pd.DataFrame:
    """Summarize returns in chronological in-sample and holdout partitions.

    This function does not fit or tune a model. It only separates a previously
    generated return stream so users can inspect whether performance persists
    in a later period. Strategy parameters must be chosen without looking at
    the holdout results.
    """
    if not 0.0 < train_fraction < 1.0:
        raise ValueError("train_fraction must be strictly between 0 and 1.")
    clean = returns.dropna().sort_index()
    split_position = int(len(clean) * train_fraction)
    if split_position < 2 or len(clean) - split_position < 2:
        raise ValueError("At least two observations are required in each partition.")

    partitions = {
        "in_sample": clean.iloc[:split_position],
        "out_of_sample": clean.iloc[split_position:],
    }
    rows = []
    for name, values in partitions.items():
        summary = performance_summary(values, periods_per_year=periods_per_year)
        rows.append(
            {
                "period": name,
                "start_date": values.index[0].date().isoformat(),
                "end_date": values.index[-1].date().isoformat(),
                **summary,
            }
        )
    return pd.DataFrame(rows).set_index("period")
