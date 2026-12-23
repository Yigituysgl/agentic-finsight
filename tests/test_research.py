import asyncio
from pathlib import Path

import pytest
from agentic_finsight.rag import RiskChunk
from agentic_finsight.research import (
    DEFAULT_PLAN,
    TREND_METRICS,
    RiskPlan,
    RiskQuery,
    collect_financials,
    find_risk_evidence,
    plan_risk_queries,
    planning_context,
)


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


class FakePlannerLLM:
    """Stands in for ChatGroq: returns the given plan, or fails a set number of times first."""

    def __init__(self, plan=None, failures=0):
        self.plan = plan
        self.failures = failures
        self.calls = 0

    def with_structured_output(self, schema, include_raw=False):
        return self

    def invoke(self, messages):
        self.calls += 1
        if self.calls <= self.failures:
            raise RuntimeError("rate limited")
        return {"parsed": self.plan, "parsing_error": None, "raw": None}


def msft_financials():
    return asyncio.run(collect_financials(fake_tools(), "MSFT"))


def test_planning_context_is_compact_and_carries_the_figures():
    context = planning_context(msft_financials())

    assert len(context) < 3_000
    assert "FreeCashFlowMargin" in context
    assert "ShortTermInvestments is not reported" in context


def test_planner_returns_llm_queries():
    query = RiskQuery(
        topic="AI capex", query="datacenter investment", reason="capex rose"
    )
    llm = FakePlannerLLM(plan=RiskPlan(queries=[query]))

    queries, warnings = plan_risk_queries(llm, msft_financials())

    assert queries == [query]
    assert warnings == []


def test_planner_retries_once_then_falls_back_to_default_plan():
    llm = FakePlannerLLM(failures=2)

    queries, warnings = plan_risk_queries(llm, msft_financials())

    assert queries == DEFAULT_PLAN
    assert llm.calls == 2
    assert "RuntimeError" in warnings[0]


class FakeIndex:
    """Stands in for RiskIndex: returns fixed search results for each query."""

    def __init__(self, results):
        self.results = results

    def search(self, name, query, k):
        return self.results[query][:k]


def test_evidence_keeps_each_chunk_once():
    first, second, third = (
        RiskChunk(f"risk:{n}", "text", "MSFT", "url") for n in (1, 2, 3)
    )
    index = FakeIndex({"q1": [first, second], "q2": [second, third]})
    queries = [
        RiskQuery(topic="t1", query="q1", reason="r"),
        RiskQuery(topic="t2", query="q2", reason="r"),
    ]

    evidence = find_risk_evidence(index, "msft", queries)

    assert [chunk.id for chunk in evidence] == ["risk:1", "risk:2", "risk:3"]
