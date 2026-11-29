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
    """Build interpretable rates, inflation, labor, dollar, and volatility features.

    CPI year-over-year inflation uses 12 monthly observations. The real policy
    rate is a simple ex-post proxy (nominal fed funds minus CPI inflation),
    not a market-implied real yield. The 10y-2y spread uses matched dates only.
    No mixed-frequency forward filling or release-date assumptions are made.
    """
    features = pd.DataFrame(index=raw.index)

    if {"treasury_10y", "treasury_2y"}.issubset(raw.columns):
        features["yield_curve_10y_2y"] = raw["treasury_10y"] - raw["treasury_2y"]
    if "cpi" in raw.columns:
        features["cpi_yoy_pct"] = raw["cpi"].pct_change(12, fill_method=None) * 100.0
    if {"fed_funds_rate", "cpi"}.issubset(raw.columns):
        inflation = raw["cpi"].pct_change(12, fill_method=None) * 100.0
        features["ex_post_real_policy_rate_proxy"] = raw["fed_funds_rate"] - inflation
    if "unemployment_rate" in raw.columns:
        features["unemployment_change_3m"] = raw["unemployment_rate"].diff(3)
    if "trade_weighted_usd" in raw.columns:
        features["usd_return_1m_pct"] = raw["trade_weighted_usd"].pct_change(
            21, fill_method=None
        ) * 100.0
    if "vix" in raw.columns:
        features["vix_change_1m"] = raw["vix"].diff(21)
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
