"""Deterministic data collection for the Researcher agent.

Figures come straight from the SEC MCP tools. No LLM is involved, so the
same ticker always produces the same inputs for the analysis.
"""

from typing import Any

from agentic_finsight.mcp_client import parse_tool_result

TREND_METRICS = ("Revenues", "NetIncomeLoss", "FreeCashFlow", "FreeCashFlowMargin")
TREND_YEARS = 5


async def call_tool(tools: dict[str, Any], name: str, args: dict[str, Any]) -> Any:
    """Call one MCP tool by name and return its decoded JSON payload."""
    return parse_tool_result(await tools[name].ainvoke(args))


async def collect_financials(tools: dict[str, Any], ticker: str) -> dict[str, Any]:
    """Fetch profile, latest ratios, five-year trends and the latest 10-K for one ticker."""
    ticker = ticker.upper()

    filings = await call_tool(
        tools, "list_filings", {"ticker": ticker, "form_type": "10-K", "limit": 1}
    )
    if not filings:
        raise ValueError(f"No 10-K filing found for {ticker}")

    trends = {}
    for metric in TREND_METRICS:
        args = {"ticker": ticker, "metric": metric, "years": TREND_YEARS}
        trends[metric] = await call_tool(tools, "get_metric_trend", args)

    return {
        "ticker": ticker,
        "profile": await call_tool(tools, "get_company_profile", {"ticker": ticker}),
        "ratios": await call_tool(tools, "get_financial_ratios", {"ticker": ticker}),
        "trends": trends,
        "latest_10k": filings[0],
    }
