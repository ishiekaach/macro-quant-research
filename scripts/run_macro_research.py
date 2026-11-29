"""Download and summarize a small FRED macro indicator panel."""

from pathlib import Path

from quantlab.data.fred import FredClient
from quantlab.macro import build_macro_features, download_macro_series


def main() -> None:
    """Fetch native-frequency FRED series and write raw/features CSV files."""
    output = Path("reports/generated")
    output.mkdir(parents=True, exist_ok=True)

    raw = download_macro_series(FredClient(), start="2000-01-01")
    features = build_macro_features(raw)
    raw.to_csv(output / "fred_macro_raw_native_frequency.csv")
    features.to_csv(output / "macro_features_native_frequency.csv")

    print("Latest available observations by series (observation date, not release date):")
    print(raw.apply(lambda column: column.dropna().tail(1)))
    print("\nLatest derived macro features:")
    print(features.dropna(how="all").tail(1).T)


if __name__ == "__main__":
    main()
