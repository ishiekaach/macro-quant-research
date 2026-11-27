"""Healthcare-unicorn ingestion with explicit missingness preservation."""
from pathlib import Path
import pandas as pd

ALIASES = {
    "company": ["company", "company_name", "name"],
    "valuation_usd_bn": ["valuation_usd_bn", "valuation", "valuation ($b)", "valuation_usd_b"],
    "date_joined": ["date_joined", "date joined", "joined_date"],
    "country": ["country"], "city": ["city"], "industry": ["industry"],
    "select_investors": ["select_investors", "select investors", "investors"],
    "revenue_usd": ["revenue_usd", "revenue"],
    "funding_usd": ["funding_usd", "total_funding", "funding"],
    "valuation_date": ["valuation_date"], "source_url": ["source_url", "url"],
    "source_name": ["source_name", "source"], "source_date": ["source_date"],
}


def _number(value):
    """Parse numeric currency text; return None for unknown or unparseable values."""
    if pd.isna(value) or str(value).strip().lower() in {"", "-", "n/a", "unknown"}:
        return None
    try:
        return float(str(value).replace("$", "").replace(",", "").strip())
    except ValueError:
        return None


def load_unicorn_data(path: str | Path) -> pd.DataFrame:
    """Load CSV/XLSX, standardize recognized fields, and retain original extra columns.

    Missing revenue/funding remain NaN. No company financial values are imputed.
    """
    source = Path(path)
    if source.suffix.lower() == ".csv":
        frame = pd.read_csv(source)
    elif source.suffix.lower() in {".xlsx", ".xls"}:
        frame = pd.read_excel(source)
    else:
        raise ValueError("Supported file types are .csv, .xlsx, and .xls.")
    columns = {str(c).strip().lower(): c for c in frame.columns}
    rename = {}
    for standard, candidates in ALIASES.items():
        for candidate in candidates:
            if candidate in columns:
                rename[columns[candidate]] = standard
                break
    frame = frame.rename(columns=rename)
    if "company" not in frame:
        raise ValueError("Input must contain a company column.")
    for column in ["valuation_usd_bn", "revenue_usd", "funding_usd"]:
        if column in frame:
            frame[column] = frame[column].map(_number)
        elif column in {"revenue_usd", "funding_usd"}:
            frame[column] = float("nan")
    for column in ["date_joined", "valuation_date", "source_date"]:
        if column in frame:
            frame[column] = pd.to_datetime(frame[column], errors="coerce")
    if "select_investors" in frame:
        frame["select_investors"] = frame["select_investors"].fillna("").astype(str)
    return frame
