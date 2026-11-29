"""Enrich a healthcare-company dataset with public SEC annual facts where CIKs are verified."""

import argparse
import time
from pathlib import Path

import pandas as pd

from quantlab.data.sec import SecCompanyFactsClient, extract_annual_facts
from quantlab.healthcare import load_unicorn_data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Healthcare company CSV or XLSX.")
    parser.add_argument(
        "--mapping",
        default="data/reference/sec_cik_mapping.csv",
        help="Manually verified company-to-CIK mapping CSV.",
    )
    parser.add_argument(
        "--output",
        default="reports/generated/healthcare_sec_annual_facts.csv",
        help="Output path for long-format SEC metrics.",
    )
    args = parser.parse_args()

    companies = load_unicorn_data(args.input)
    mapping = pd.read_csv(args.mapping)
    required = {"company", "cik"}
    if not required.issubset(mapping.columns):
        raise ValueError(f"Mapping file must contain columns: {sorted(required)}")

    mapping = mapping.dropna(subset=["company", "cik"])
    cik_by_company = {
        str(row["company"]).strip().casefold(): str(row["cik"]).strip()
        for _, row in mapping.iterrows()
    }
    client = SecCompanyFactsClient()
    extracted = []

    for company in companies["company"].dropna().astype(str).unique():
        cik = cik_by_company.get(company.strip().casefold())
        if cik is None:
            continue
        payload = client.get_company_facts(cik)
        facts = extract_annual_facts(payload, cik=cik, company_name=company)
        if not facts.empty:
            extracted.append(facts)
        time.sleep(0.15)

    result = (
        pd.concat(extracted, ignore_index=True)
        if extracted
        else pd.DataFrame(
            columns=[
                "company_name", "cik", "metric", "tag", "value", "unit",
                "period_start", "period_end", "filing_date", "form", "source_url",
            ]
        )
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    print(f"Saved {len(result)} reported metric rows to {output}")
    print(f"Companies matched to a verified CIK: {len(extracted)}")


if __name__ == "__main__":
    main()
