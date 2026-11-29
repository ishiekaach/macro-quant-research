"""Download and summarize a small FRED macro indicator panel."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from quantlab.data.fred import FredClient
from quantlab.macro import build_macro_features, download_macro_series


def main() -> None:
    """Fetch native-frequency FRED series and write raw/features CSV files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--as-of-date", help="Optional historical FRED/ALFRED vintage date.")
    args = parser.parse_args()

    output = Path("reports/generated")
    output.mkdir(parents=True, exist_ok=True)

    raw = download_macro_series(
        FredClient(), start="2000-01-01", as_of_date=args.as_of_date
    )
    features = build_macro_features(raw)
    raw.to_csv(output / "fred_macro_raw_native_frequency.csv")
    features.to_csv(output / "macro_features_native_frequency.csv")
    metadata = {
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "observation_start": "2000-01-01",
        "as_of_vintage_date": args.as_of_date,
        "series": raw.columns.tolist(),
        "frequency_policy": "Native observation dates retained; no forward filling.",
    }
    (output / "macro_retrieval_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    print("Latest available observations by series (observation date, not release date):")
    print(raw.apply(lambda column: column.dropna().tail(1)))
    print("\nLatest derived macro features:")
    print(features.dropna(how="all").tail(1).T)


if __name__ == "__main__":
    main()
