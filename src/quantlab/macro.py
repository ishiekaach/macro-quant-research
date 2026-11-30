"""Macro data collection and transparent indicator construction."""

from collections.abc import Iterable

import pandas as pd

from quantlab.data.fred import FredClient

DEFAULT_FRED_SERIES = {
    "fed_funds_rate": "FEDFUNDS",
    "treasury_2y": "DGS2",
    "treasury_10y": "DGS10",
    "cpi": "CPIAUCSL",
    "unemployment_rate": "UNRATE",
    "trade_weighted_usd": "DTWEXBGS",
    "vix": "VIXCLS",
}


def download_macro_series(
    client: FredClient,
    *,
    start: str,
    end: str | None = None,
    series_map: dict[str, str] | None = None,
    as_of_date: str | None = None,
) -> pd.DataFrame:
    """Download selected FRED series and retain their native observation dates.

    This function deliberately does not forward-fill mixed-frequency series.
    Observation dates are not release timestamps. When as_of_date is supplied,
    FRED/ALFRED returns the vintage visible for that real-time date; it does not
    establish the intraday release time.
    """
    selected = series_map or DEFAULT_FRED_SERIES
    if not selected:
        raise ValueError("At least one FRED series must be selected.")
    if len(set(selected.values())) != len(selected):
        raise ValueError("Duplicate FRED series IDs are not allowed in one panel.")

    columns = {
        alias: client.get_series(
            series_id,
            start=start,
            end=end,
            realtime_start=as_of_date,
            realtime_end=as_of_date,
        )
        for alias, series_id in selected.items()
    }
    return pd.concat(columns, axis=1).sort_index()


def build_macro_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Build features using each series' own observation frequency.

    Monthly CPI, unemployment, and policy-rate transformations are calculated
    over non-missing monthly observations, not rows in the union of daily and
    monthly timestamps. Daily market series use their own observed trading
    observations. Results retain their original observation dates and are not
    forward-filled. Observation dates are not release timestamps.
    """
    features = pd.DataFrame(index=raw.index)

    if {"treasury_10y", "treasury_2y"}.issubset(raw.columns):
        features["yield_curve_10y_2y"] = raw["treasury_10y"] - raw["treasury_2y"]

    inflation = None
    if "cpi" in raw.columns:
        cpi = raw["cpi"].dropna()
        inflation = cpi.pct_change(12, fill_method=None) * 100.0
        features["cpi_yoy_pct"] = inflation.reindex(raw.index)

    if {"fed_funds_rate", "cpi"}.issubset(raw.columns) and inflation is not None:
        policy_rate = raw["fed_funds_rate"].dropna()
        real_policy = policy_rate.sub(inflation, fill_value=None)
        features["ex_post_real_policy_rate_proxy"] = real_policy.reindex(raw.index)

    if "unemployment_rate" in raw.columns:
        unemployment = raw["unemployment_rate"].dropna()
        features["unemployment_change_3m"] = unemployment.diff(3).reindex(raw.index)

    if "trade_weighted_usd" in raw.columns:
        dollar = raw["trade_weighted_usd"].dropna()
        dollar_return = dollar.pct_change(21, fill_method=None) * 100.0
        features["usd_return_1m_pct"] = dollar_return.reindex(raw.index)

    if "vix" in raw.columns:
        vix = raw["vix"].dropna()
        features["vix_change_1m"] = vix.diff(21).reindex(raw.index)

    return features


def select_fred_series(
    aliases: Iterable[str],
    series_map: dict[str, str] | None = None,
) -> dict[str, str]:
    """Select a validated subset of known FRED series aliases."""
    available = series_map or DEFAULT_FRED_SERIES
    requested = list(aliases)
    if len(set(requested)) != len(requested):
        raise ValueError("FRED series aliases must be unique.")
    unknown = sorted(set(requested).difference(available))
    if unknown:
        raise ValueError(f"Unknown macro series aliases: {unknown}")
    return {alias: available[alias] for alias in requested}
