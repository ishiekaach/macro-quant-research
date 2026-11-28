"""Market-model event studies for macroeconomic and corporate announcements."""

from collections.abc import Iterable

import numpy as np
import pandas as pd


def market_model_event_study(
    asset_returns: pd.Series,
    benchmark_returns: pd.Series,
    event_dates: Iterable[str | pd.Timestamp],
    *,
    estimation_window: int = 120,
    estimation_gap: int = 20,
    event_window: tuple[int, int] = (-5, 5),
    min_estimation_observations: int = 60,
) -> pd.DataFrame:
    """Estimate abnormal returns around dated events using a market model.

    For each event, alpha and beta are estimated only from observations before
    the event window, ending estimation_gap trading observations before the
    event. The returned rows contain event-time actual, expected, abnormal,
    and cumulative abnormal returns (CAR).

    Event dates must exactly match the aligned return index. Inputs must be
    periodic returns, not price levels. Results are descriptive and do not
    establish that an event caused the observed price movement.
    """
    start_day, end_day = event_window
    if start_day > 0 or end_day < 0 or start_day > end_day:
        raise ValueError("event_window must straddle event day 0.")
    if estimation_window < 2 or estimation_gap < 0:
        raise ValueError("estimation_window must be >= 2 and gap must be non-negative.")
    if min_estimation_observations < 2 or min_estimation_observations > estimation_window:
        raise ValueError("min_estimation_observations must be between 2 and estimation_window.")

    data = pd.concat(
        [asset_returns.rename("asset"), benchmark_returns.rename("benchmark")],
        axis=1,
        join="inner",
    ).dropna().sort_index()
    if not data.index.is_unique:
        raise ValueError("Return indexes must contain unique dates.")

    rows: list[dict[str, object]] = []
    for event_number, raw_date in enumerate(event_dates):
        event_date = pd.Timestamp(raw_date)
        if event_date not in data.index:
            raise ValueError(f"Event date {event_date.date()} is not in the return index.")

        event_position = int(data.index.get_loc(event_date))
        estimation_end = event_position - estimation_gap
        estimation_start = estimation_end - estimation_window
        event_start = event_position + start_day
        event_end = event_position + end_day

        if estimation_start < 0 or estimation_end > event_position:
            raise ValueError(f"Insufficient pre-event history for {event_date.date()}.")
        if event_start < 0 or event_end >= len(data):
            raise ValueError(f"Insufficient event-window data for {event_date.date()}.")

        estimation = data.iloc[estimation_start:estimation_end]
        if len(estimation) < min_estimation_observations:
            raise ValueError(f"Insufficient estimation observations for {event_date.date()}.")

        x = estimation["benchmark"].to_numpy(dtype=float)
        y = estimation["asset"].to_numpy(dtype=float)
        design = np.column_stack([np.ones(len(x)), x])
        coefficients, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
        if rank < 2:
            raise ValueError(f"Benchmark returns are constant for {event_date.date()}.")

        event_data = data.iloc[event_start : event_end + 1].copy()
        expected = coefficients[0] + coefficients[1] * event_data["benchmark"]
        abnormal = event_data["asset"] - expected
        cumulative = abnormal.cumsum()

        for offset, date in zip(range(start_day, end_day + 1), event_data.index, strict=True):
            rows.append(
                {
                    "event_number": event_number,
                    "event_date": event_date,
                    "date": date,
                    "relative_day": offset,
                    "actual_return": float(event_data.loc[date, "asset"]),
                    "expected_return": float(expected.loc[date]),
                    "abnormal_return": float(abnormal.loc[date]),
                    "cumulative_abnormal_return": float(cumulative.loc[date]),
                    "market_alpha": float(coefficients[0]),
                    "market_beta": float(coefficients[1]),
                }
            )

    return pd.DataFrame(rows)
