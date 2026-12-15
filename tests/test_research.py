import asyncio
from pathlib import Path

import pytest

from agentic_finsight.research import TREND_METRICS, collect_financials

FIXTURES = Path(__file__).parent / "fixtures" / "msft"


def recorded(name: str) -> str:
    return (FIXTURES / f"{name}.json").read_text(encoding="utf-8")


class FakeTool:
    """Replays a recorded MCP response instead of calling the SEC server."""

    def __init__(self, respond):
        self.respond = respond

    async def ainvoke(self, args):
        return [{"type": "text", "text": self.respond(args)}]


def fake_tools():
    return {
        "get_company_profile": FakeTool(lambda args: recorded("profile")),
        "get_financial_ratios": FakeTool(lambda args: recorded("ratios")),
        "list_filings": FakeTool(lambda args: recorded("filings")),
        "get_metric_trend": FakeTool(lambda args: recorded(f"trend_{args['metric']}")),
    }


def test_collects_all_sections_for_msft():
    data = asyncio.run(collect_financials(fake_tools(), "msft"))

    assert data["ticker"] == "MSFT"
    assert data["latest_10k"]["url"].endswith("msft-20260630.htm")
    assert set(data["trends"]) == set(TREND_METRICS)
    assert data["trends"]["Revenues"]["cagr"] == 0.1374


def test_rejects_company_without_10k():
    tools = fake_tools()
    tools["list_filings"] = FakeTool(lambda args: "[]")

    with pytest.raises(ValueError, match="No 10-K"):
        asyncio.run(collect_financials(tools, "MSFT"))
