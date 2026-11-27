import pandas as pd
from quantlab.healthcare import load_unicorn_data


def test_import_preserves_missing_financials(tmp_path):
    path = tmp_path / "companies.csv"
    pd.DataFrame({
        "Company": ["Example Health"], "Valuation ($B)": ["$1.8"],
        "Date Joined": ["8/20/15"], "Country": ["United States"],
    }).to_csv(path, index=False)
    data = load_unicorn_data(path)
    assert data.loc[0, "company"] == "Example Health"
    assert data.loc[0, "valuation_usd_bn"] == 1.8
    assert pd.isna(data.loc[0, "revenue_usd"])
    assert pd.isna(data.loc[0, "funding_usd"])
