"""SEC EDGAR company-facts retrieval for publicly reporting healthcare companies."""

import os

import pandas as pd
import requests
from dotenv import load_dotenv


ANNUAL_FORMS = {"10-K", "20-F", "40-F"}
DEFAULT_TAGS = {
    "revenue": [
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "Revenues",
        "SalesRevenueNet",
    ],
    "net_income": ["NetIncomeLoss"],
    "operating_income": ["OperatingIncomeLoss"],
    "total_assets": ["Assets"],
    "cash_and_equivalents": ["CashAndCashEquivalentsAtCarryingValue"],
}


class SecCompanyFactsClient:
    """Small SEC companyfacts client that respects the SEC user-agent requirement."""

    base_url = "https://data.sec.gov/api/xbrl/companyfacts"

    def __init__(self, user_agent: str | None = None, session=None, timeout: float = 20.0):
        load_dotenv()
        self.user_agent = user_agent or os.getenv("SEC_USER_AGENT")
        if not self.user_agent or "@" not in self.user_agent:
            raise ValueError(
                "Set SEC_USER_AGENT to an identifying application name and contact email."
            )
        self.session = session or requests.Session()
        self.timeout = timeout

    @staticmethod
    def normalize_cik(cik: str | int) -> str:
        """Return a ten-digit zero-padded CIK."""
        digits = "".join(character for character in str(cik) if character.isdigit())
        if not digits or len(digits) > 10:
            raise ValueError("CIK must contain between 1 and 10 digits.")
        return digits.zfill(10)

    def get_company_facts(self, cik: str | int) -> dict:
        """Fetch the latest SEC companyfacts payload for a CIK."""
        normalized = self.normalize_cik(cik)
        response = self.session.get(
            f"{self.base_url}/CIK{normalized}.json",
            headers={"User-Agent": self.user_agent, "Accept-Encoding": "gzip, deflate"},
            timeout=self.timeout,
        )
        response.raise_for_status()
        payload = response.json()
        if "facts" not in payload:
            raise ValueError(f"SEC companyfacts response for CIK {normalized} has no facts.")
        return payload


def extract_annual_facts(
    payload: dict,
    *,
    cik: str | int,
    company_name: str | None = None,
    tags: dict[str, list[str]] | None = None,
) -> pd.DataFrame:
    """Extract latest annual reported values from SEC companyfacts.

    Duration metrics are restricted to annual filings and approximately
    year-long reporting periods. Instant metrics such as assets use the
    fiscal-year-end facts from annual filings. Values are reported as filed;
    this helper does not harmonize currencies, accounting standards, or
    restatement histories.
    """
    selected_tags = tags or DEFAULT_TAGS
    facts = payload.get("facts", {}).get("us-gaap", {})
    normalized_cik = SecCompanyFactsClient.normalize_cik(cik)
    rows: list[dict] = []

    for metric, candidates in selected_tags.items():
        chosen_tag = next((tag for tag in candidates if tag in facts), None)
        if chosen_tag is None:
            continue
        fact = facts[chosen_tag]
        for unit, observations in fact.get("units", {}).items():
            frame = pd.DataFrame(observations)
            if frame.empty or not {"end", "form", "filed", "val"}.issubset(frame.columns):
                continue
            frame = frame[frame["form"].isin(ANNUAL_FORMS)].copy()
            if frame.empty:
                continue
            frame["end"] = pd.to_datetime(frame["end"], errors="coerce")
            frame["filed"] = pd.to_datetime(frame["filed"], errors="coerce")
            if "start" in frame:
                frame["start"] = pd.to_datetime(frame["start"], errors="coerce")
                duration_days = (frame["end"] - frame["start"]).dt.days
                duration_facts = frame["start"].notna()
                frame = frame[
                    ~duration_facts | duration_days.between(300, 400)
                ].copy()
            frame = frame.dropna(subset=["end", "filed", "val"])
            if frame.empty:
                continue
            frame = frame.sort_values(["end", "filed"]).drop_duplicates(
                subset=["end"], keep="last"
            )
            latest = frame.iloc[-1]
            rows.append(
                {
                    "company_name": company_name or payload.get("entityName"),
                    "cik": normalized_cik,
                    "metric": metric,
                    "tag": chosen_tag,
                    "value": float(latest["val"]),
                    "unit": unit,
                    "period_start": (
                        latest["start"].date().isoformat()
                        if "start" in frame.columns and pd.notna(latest.get("start"))
                        else None
                    ),
                    "period_end": latest["end"].date().isoformat(),
                    "filing_date": latest["filed"].date().isoformat(),
                    "form": latest["form"],
                    "source_url": (
                        f"https://data.sec.gov/api/xbrl/companyfacts/CIK{normalized_cik}.json"
                    ),
                }
            )

    return pd.DataFrame(rows)
