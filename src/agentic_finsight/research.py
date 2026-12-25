"""Data collection and risk planning for the Researcher agent.

Figures come straight from the SEC MCP tools without an LLM, so the same ticker
always produces the same inputs. The LLM only decides which risks to look up.
"""

import json
from typing import Any

from pydantic import BaseModel, Field

from agentic_finsight.config import STRUCTURED_OUTPUT_METHOD
from agentic_finsight.mcp_client import parse_tool_result
from agentic_finsight.rag import RiskChunk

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


PLANNER_PROMPT = """You plan the risk research for an equity analyst.
Given a company's profile and key figures, choose the five risks most worth checking in
its latest 10-K risk factors. Prefer risks that the figures point to, such as falling
margins, heavy investment or rising debt, over generic ones. For each risk, write a search
query the way the company's own risk factors would describe it, without the company name,
for example "investments in AI infrastructure may not earn adequate returns". Do not use
the words "risk factor" or "10-K" in queries."""


class RiskQuery(BaseModel):
    topic: str = Field(
        description="Short name of the risk, for example 'AI regulation'"
    )
    query: str = Field(
        description="Plain-language description of the risk to search for"
    )
    reason: str = Field(
        description="Which figure or business fact makes this risk worth checking"
    )


class RiskPlan(BaseModel):
    queries: list[RiskQuery] = Field(description="Exactly five risks to search for")


DEFAULT_PLAN = [
    RiskQuery(
        topic="Competition",
        query="competitors and pricing pressure",
        reason="default plan",
    ),
    RiskQuery(
        topic="Regulation",
        query="laws and regulation affecting the business",
        reason="default plan",
    ),
    RiskQuery(
        topic="Cybersecurity",
        query="cyberattacks and data breaches",
        reason="default plan",
    ),
    RiskQuery(
        topic="Macroeconomy",
        query="economic downturn and weaker demand",
        reason="default plan",
    ),
    RiskQuery(
        topic="Supply chain",
        query="supplier and supply chain disruption",
        reason="default plan",
    ),
]


def planning_context(financials: dict[str, Any]) -> str:
    """Summarise the collected figures compactly enough to send to the planner."""
    ratios = financials["ratios"]
    trends = {
        metric: [[point["period_end"][:4], point["value"]] for point in trend["points"]]
        for metric, trend in financials["trends"].items()
    }
    context = {
        "profile": financials["profile"],
        "fiscal_year_end": ratios["period_end"],
        "latest_ratios": {ratio["name"]: ratio["value"] for ratio in ratios["ratios"]},
        "data_warnings": ratios["warnings"],
        "five_year_trends": trends,
    }
    return json.dumps(context, separators=(",", ":"))


def plan_risk_queries(
    llm: Any, financials: dict[str, Any]
) -> tuple[list[RiskQuery], list[str]]:
    """Ask the LLM which risks to search for; fall back to a fixed plan if it fails twice."""
    planner = llm.with_structured_output(
        RiskPlan, method=STRUCTURED_OUTPUT_METHOD, include_raw=True
    )
    messages = [("system", PLANNER_PROMPT), ("human", planning_context(financials))]
    problems = []
    for _ in range(2):
        try:
            result = planner.invoke(messages)
        # Any API or validation failure is recorded and retried; the report must not stop here.
        except Exception as error:  # noqa: BLE001
            problems.append(f"{type(error).__name__}: {str(error)[:300]}")
            continue
        if result["parsed"] is not None:
            return result["parsed"].queries, []
        problems.append("invalid structured output")
    warning = (
        f"Risk planner failed ({', '.join(problems)}); used the default risk plan."
    )
    return DEFAULT_PLAN, [warning]


# Three chunks per risk keeps the Analyst's input under Groq's 8K tokens-per-minute limit.
EVIDENCE_PER_QUERY = 3


def find_risk_evidence(
    index: Any, collection: str, queries: list[RiskQuery], k: int = EVIDENCE_PER_QUERY
) -> list[RiskChunk]:
    """Search the filing's risk chunks for each planned risk, keeping each chunk once."""
    evidence: dict[str, RiskChunk] = {}
    for query in queries:
        for chunk in index.search(collection, query.query, k=k):
            evidence.setdefault(chunk.id, chunk)
    return list(evidence.values())
