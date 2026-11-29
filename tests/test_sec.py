import pandas as pd
import pytest

from quantlab.data.sec import SecCompanyFactsClient, extract_annual_facts


def sample_payload():
    return {
        "entityName": "Example Health Inc.",
        "facts": {
            "us-gaap": {
                "Revenues": {
                    "units": {
                        "USD": [
                            {
                                "start": "2023-01-01",
                                "end": "2023-12-31",
                                "val": 1000000,
                                "form": "10-K",
                                "filed": "2024-02-15",
                                "fy": 2023,
                                "fp": "FY",
                            },
                            {
                                "start": "2024-01-01",
                                "end": "2024-12-31",
                                "val": 1250000,
                                "form": "10-K",
                                "filed": "2025-02-15",
                                "fy": 2024,
                                "fp": "FY",
                            },
                            {
                                "start": "2024-01-01",
                                "end": "2024-03-31",
                                "val": 250000,
                                "form": "10-Q",
                                "filed": "2024-05-01",
                            },
                        ]
                    }
                },
                "Assets": {
                    "units": {
                        "USD": [
                            {
                                "end": "2024-12-31",
                                "val": 5000000,
                                "form": "10-K",
                                "filed": "2025-02-15",
                            }
                        ]
                    }
                },
            }
        },
    }


def test_extract_annual_facts_selects_latest_annual_values():
    result = extract_annual_facts(
        sample_payload(), cik="1234", company_name="Example Health Inc."
    )
    revenue = result[result["metric"] == "revenue"].iloc[0]
    assets = result[result["metric"] == "total_assets"].iloc[0]

    assert revenue["value"] == 1250000
    assert revenue["period_end"] == "2024-12-31"
    assert revenue["filing_date"] == "2025-02-15"
    assert assets["value"] == 5000000
    assert result["cik"].iloc[0] == "0000001234"


def test_extract_annual_facts_returns_empty_when_tags_unavailable():
    result = extract_annual_facts({"facts": {"us-gaap": {}}}, cik=1234)
    assert result.empty


def test_normalize_cik_validates_and_pads():
    assert SecCompanyFactsClient.normalize_cik("320193") == "0000320193"
    with pytest.raises(ValueError):
        SecCompanyFactsClient.normalize_cik("")


def test_sec_client_requires_identifying_user_agent():
    with pytest.raises(ValueError, match="SEC_USER_AGENT"):
        SecCompanyFactsClient(user_agent="")


class FakeSecResponse:
    def raise_for_status(self):
        return None

    def json(self):
        return {"facts": {"us-gaap": {}}}


class FakeSecSession:
    def __init__(self):
        self.request = None

    def get(self, url, **kwargs):
        self.request = (url, kwargs)
        return FakeSecResponse()


def test_sec_client_sends_user_agent_and_normalized_cik():
    session = FakeSecSession()
    client = SecCompanyFactsClient(
        user_agent="ResearchLab test@example.com",
        session=session,
    )
    payload = client.get_company_facts("1234")

    assert "facts" in payload
    assert session.request[0].endswith("/CIK0000001234.json")
    assert session.request[1]["headers"]["User-Agent"] == "ResearchLab test@example.com"
