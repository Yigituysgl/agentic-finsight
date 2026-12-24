"""LangGraph workflow that runs the agents in order and shares their results through one state."""

import operator
from collections.abc import Callable
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph

from agentic_finsight.analyst import Analysis, analyze, evidence_catalog
from agentic_finsight.rag import RiskChunk, collection_name, split_risk_factors
from agentic_finsight.reporter import Report, write_report
from agentic_finsight.research import (
    RiskQuery,
    collect_financials,
    find_risk_evidence,
    plan_risk_queries,
)


class ReportState(TypedDict, total=False):
    ticker: str
    financials: dict[str, Any]
    risk_plan: list[RiskQuery]
    evidence: list[RiskChunk]
    analysis: Analysis
    report: Report
    # Every agent adds its own warnings, so the reducer appends instead of overwriting.
    warnings: Annotated[list[str], operator.add]


def build_graph(
    tools: dict[str, Any],
    index: Any,
    planner_llm: Any,
    analyst_llm: Any,
    reporter_llm: Any,
    load_risk_text: Callable[[str], str],
) -> Any:
    """Wire the Researcher, the Analyst and the Reporter into a compiled LangGraph app."""

    async def researcher(state: ReportState) -> dict[str, Any]:
        ticker = state["ticker"].upper()
        financials = await collect_financials(tools, ticker)
        filing = financials["latest_10k"]
        name = collection_name(ticker, filing["accession_number"])
        index.index(
            name,
            split_risk_factors(load_risk_text(filing["url"]), ticker, filing["url"]),
        )
        plan, warnings = plan_risk_queries(planner_llm, financials)
        evidence = find_risk_evidence(index, name, plan)
        return {
            "financials": financials,
            "risk_plan": plan,
            "evidence": evidence,
            "warnings": warnings,
        }

    def analyst(state: ReportState) -> dict[str, Any]:
        analysis, warnings = analyze(
            analyst_llm, state["financials"], state["evidence"]
        )
        return {"analysis": analysis, "warnings": warnings}

    def reporter(state: ReportState) -> dict[str, Any]:
        financials = state["financials"]
        catalog = evidence_catalog(financials, state["evidence"])
        report, warnings = write_report(
            reporter_llm,
            state["analysis"],
            catalog,
            financials["ratios"]["company_name"],
        )
        return {"report": report, "warnings": warnings}

    graph = StateGraph(ReportState)
    graph.add_node("researcher", researcher)
    graph.add_node("analyst", analyst)
    graph.add_node("reporter", reporter)
    graph.add_edge(START, "researcher")
    graph.add_edge("researcher", "analyst")
    graph.add_edge("analyst", "reporter")
    graph.add_edge("reporter", END)
    return graph.compile()
