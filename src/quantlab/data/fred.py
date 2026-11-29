"""Minimal client for the Federal Reserve Bank of St. Louis FRED API."""
import os
import pandas as pd
import requests
from dotenv import load_dotenv


class FredClient:
    """Retrieve FRED observations. A FRED API key is required."""
    base_url = "https://api.stlouisfed.org/fred/series/observations"

    def __init__(self, api_key=None, session=None, timeout: float = 20.0):
        load_dotenv()
        self.api_key = api_key or os.getenv("FRED_API_KEY")
        self.session = session or requests.Session()
        self.timeout = timeout

    def get_series(
        self,
        series_id: str,
        start: str | None = None,
        end: str | None = None,
        realtime_start: str | None = None,
        realtime_end: str | None = None,
    ) -> pd.Series:
        """Return a series indexed by observation date; FRED missing markers stay NaN."""
        if not series_id.strip():
            raise ValueError("series_id must be non-empty.")
        if not self.api_key:
            raise ValueError("Set FRED_API_KEY in the environment or .env file.")
        params = {"series_id": series_id, "file_type": "json",
                  "observation_start": start or "1776-07-04"}
        if end:
            params["observation_end"] = end
        if realtime_start:
            params["realtime_start"] = realtime_start
        if realtime_end:
            params["realtime_end"] = realtime_end
        if self.api_key:
            params["api_key"] = self.api_key
        response = self.session.get(self.base_url, params=params, timeout=self.timeout)
        response.raise_for_status()
        payload = response.json()
        if "error_message" in payload:
            raise ValueError(f"FRED API error: {payload['error_message']}")
        observations = payload.get("observations", [])
        if not observations:
            return pd.Series(dtype=float, name=series_id)
        frame = pd.DataFrame(observations)
        frame["date"] = pd.to_datetime(frame["date"], errors="raise")
        frame["value"] = pd.to_numeric(frame["value"].replace(".", pd.NA), errors="coerce")
        result = frame.set_index("date")["value"].astype(float).sort_index()
        result.name = series_id
        return result
