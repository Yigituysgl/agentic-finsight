import json
from pathlib import Path

import pytest

from agentic_finsight.analyst import (
    Analysis,
    Claim,
    analyze,
    evidence_catalog,
    uncited_trends,
    unreliable_ratios,
    verify_claims,
)
from agentic_finsight.rag import RiskChunk
from agentic_finsight.research import TREND_METRICS

FIXTURES = Path(__file__).parent / "fixtures" / "msft"


def load(name: str):
    return json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))


def msft_financials():
    return {
        "ticker": "MSFT",
        "profile": load("profile"),
        "ratios": load("ratios"),
        "trends": {metric: load(f"trend_{metric}") for metric in TREND_METRICS},
        "latest_10k": load("filings")[0],
    }


CHUNKS = [
    RiskChunk(
        "risk:10",
        "Our cloud and AI strategy requires substantial investments.",
        "MSFT",
        "url",
    )
]


class FakeAnalystLLM:
    """Stands in for ChatGroq: replays the given results in order."""

    def __init__(self, *results):
        self.results = list(results)
        self.calls = 0

    def with_structured_output(self, schema, **kwargs):
        return self

    def invoke(self, messages):
        self.calls += 1
        return {"parsed": self.results.pop(0), "parsing_error": None, "raw": None}


def make_analysis(*risks: Claim) -> Analysis:
    return Analysis(summary=[], strengths=[], risks=list(risks), data_caveats=[])


def test_catalog_names_figures_trends_and_risk_chunks():
    catalog = evidence_catalog(msft_financials(), CHUNKS)

    assert catalog["ratio:Net debt"] == -36549000000.0
    assert catalog["ratio:Net debt to free cash flow"] == -0.5456
    assert catalog["trend:Revenues"]["cagr"] == 0.1374
    assert catalog["trend:Revenues"]["change"]["direction"] == "up"
    assert catalog["trend:FreeCashFlowMargin"]["change"]["direction"] == "down"
    assert catalog["risk:10"].startswith("Our cloud and AI strategy")


def test_verify_drops_claims_without_real_evidence():
    catalog = evidence_catalog(msft_financials(), CHUNKS)
    good = Claim(
        statement="AI capex is heavy.", evidence=["risk:10", "trend:FreeCashFlowMargin"]
    )
    invented = Claim(statement="Margins will recover.", evidence=["risk:999"])
    unsupported = Claim(statement="Growth is strong.", evidence=[])

    verified, warnings = verify_claims(
        make_analysis(good, invented, unsupported), catalog
    )

    assert verified.risks == [good]
    assert len(warnings) == 2
    assert "risk:999" in warnings[0]


def test_analyze_retries_once_after_invalid_output():
    claim = Claim(statement="AI capex is heavy.", evidence=["risk:10"])
    llm = FakeAnalystLLM(None, make_analysis(claim))

    analysis, warnings = analyze(llm, msft_financials(), CHUNKS)

    assert analysis.risks == [claim]
    assert len(warnings) == 4
    assert "The Analyst did not discuss trend:FreeCashFlowMargin." in warnings
    assert analysis.data_caveats == [
        "CommercialPaper is not reported for 2026-06-30. Counted as zero in net debt."
    ]


def test_analyze_fails_loudly_after_two_invalid_outputs():
    with pytest.raises(ValueError, match="valid analysis"):
        analyze(FakeAnalystLLM(None, None), msft_financials(), CHUNKS)


def test_unreliable_ratios_follow_missing_inputs():
    ratios = [
        {
            "name": "Net debt to free cash flow",
            "formula": "NetDebt / FreeCashFlow",
            "inputs": {"NetDebt": 1.0, "FreeCashFlow": 1.0},
        },
        {
            "name": "Net debt",
            "formula": "LongTermDebt - CashAndEquivalents - ShortTermInvestments",
            "inputs": {"LongTermDebt": 1.0, "CashAndEquivalents": 1.0},
        },
        {
            "name": "Free cash flow",
            "formula": "OperatingCashFlow - CapitalExpenditure",
            "inputs": {"OperatingCashFlow": 1.0, "CapitalExpenditure": 1.0},
        },
    ]
    assert unreliable_ratios(ratios) == {"Net debt", "Net debt to free cash flow"}


def test_verify_checks_summary_claims():
    catalog = {"ratio:Net profit margin": 0.4031}
    analysis = Analysis(
        summary=[
            Claim(statement="Margins are high.", evidence=["ratio:Net profit margin"]),
            Claim(statement="Liquidity is ample.", evidence=[]),
        ],
        strengths=[],
        risks=[],
        data_caveats=[],
    )

    verified, warnings = verify_claims(analysis, catalog)

    assert [claim.statement for claim in verified.summary] == ["Margins are high."]
    assert len(warnings) == 1


def test_uncited_trends_are_reported():
    catalog = {"trend:Revenues": {}, "trend:FreeCashFlowMargin": {}, "risk:10": "text"}
    claim = Claim(statement="Revenue grew.", evidence=["trend:Revenues"])

    warnings = uncited_trends(make_analysis(claim), catalog)

    assert warnings == ["The Analyst did not discuss trend:FreeCashFlowMargin."]


def test_missing_commercial_paper_does_not_hide_net_debt():
    ratios = [
        {
            "name": "Net debt",
            "formula": "LongTermDebt + CommercialPaper - CashAndEquivalents",
            "inputs": {"LongTermDebt": 1.0, "CashAndEquivalents": 1.0},
        },
        {
            "name": "Net cash",
            "formula": "CashAndEquivalents - ShortTermInvestments",
            "inputs": {"CashAndEquivalents": 1.0},
        },
    ]

    assert unreliable_ratios(ratios) == {"Net cash"}
