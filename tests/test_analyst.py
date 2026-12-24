import json
from pathlib import Path

import pytest

from agentic_finsight.analyst import (
    Analysis,
    Claim,
    analyze,
    evidence_catalog,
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
    return Analysis(summary="s", strengths=[], risks=list(risks), data_caveats=[])


def test_catalog_names_figures_trends_and_risk_chunks():
    catalog = evidence_catalog(msft_financials(), CHUNKS)

    assert catalog["ratio:Net debt"] == 19359000000.0
    assert catalog["trend:Revenues"]["cagr"] == 0.1374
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
    assert warnings == []
    assert llm.calls == 2


def test_analyze_fails_loudly_after_two_invalid_outputs():
    with pytest.raises(ValueError, match="valid analysis"):
        analyze(FakeAnalystLLM(None, None), msft_financials(), CHUNKS)
