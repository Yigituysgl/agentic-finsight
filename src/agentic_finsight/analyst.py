"""Analyst agent: turns collected figures and risk evidence into claims tied to evidence ids."""

import json
import re
from typing import Any

from pydantic import BaseModel, Field

from agentic_finsight.config import STRUCTURED_OUTPUT_METHOD
from agentic_finsight.rag import RiskChunk

ANALYST_PROMPT = """You are an equity analyst writing for a busy reader.
Use only the figures and risk excerpts provided. Every claim must cite at least one evidence
id from the input, for example "ratio:Net profit margin", "trend:FreeCashFlowMargin" or
"risk:10". Do not calculate new numbers; quote figures as given. Ratios computed with a
missing input are listed under excluded_figures and are not in the evidence; mention them
only as a data gap, never as a finding. Debt to equity and return on equity can be inflated
by share buybacks, so judge leverage with net debt and net debt to free cash flow when they
are in the evidence.
Each trend states its first year, last year and direction. Discuss every trend. A trend
moving against the company, such as a falling margin, belongs under risks. Low leverage,
strong interest coverage and rising revenue or margins are strengths; never present a sign
of financial strength as a risk."""


class Claim(BaseModel):
    statement: str = Field(
        description="One analytical sentence that quotes figures as given"
    )
    evidence: list[str] = Field(
        description="Evidence ids from the input that support the sentence"
    )


class Analysis(BaseModel):
    summary: list[Claim] = Field(
        description="Two or three claims on the company's financial position"
    )
    strengths: list[Claim] = Field(description="Up to four strengths")
    risks: list[Claim] = Field(
        description="Up to five risks, combining figures and risk excerpts"
    )
    data_caveats: list[str] = Field(
        description="Data warnings the reader must know about"
    )


# Measured across 25 companies: most that report no commercial paper issue none, and any
# gap is small next to their debt, so it may count as zero. A missing cash item can flip net
# debt from net cash to net debt, so every other missing input still hides the ratio.
ZERO_WHEN_MISSING = {"CommercialPaper"}


def _compact(name: str) -> str:
    return name.replace(" ", "").lower()


def _direction(start: float, end: float) -> str:
    if end > start:
        return "up"
    if end < start:
        return "down"
    return "flat"


def unreliable_ratios(ratios: list[dict[str, Any]]) -> set[str]:
    """Find ratios computed with a missing input, directly or through another such ratio."""
    # A prompt asking the model to be careful with these figures was not followed, so the
    # code keeps them out of the evidence instead.
    unreliable: set[str] = set()
    changed = True
    while changed:
        changed = False
        for ratio in ratios:
            if ratio["name"] in unreliable:
                continue
            terms = set(re.findall(r"[A-Za-z]+", ratio["formula"]))
            missing = terms - set(ratio["inputs"]) - ZERO_WHEN_MISSING
            compact_terms = {_compact(term) for term in terms}
            inherited = any(_compact(name) in compact_terms for name in unreliable)
            if missing or inherited:
                unreliable.add(ratio["name"])
                changed = True
    return unreliable


def evidence_catalog(
    financials: dict[str, Any], chunks: list[RiskChunk]
) -> dict[str, Any]:
    """Give every reliable figure and risk excerpt an id that the Analyst can cite."""
    ratios = financials["ratios"]["ratios"]
    excluded = unreliable_ratios(ratios)
    catalog: dict[str, Any] = {
        f"ratio:{ratio['name']}": ratio["value"]
        for ratio in ratios
        if ratio["name"] not in excluded
    }
    for metric, trend in financials["trends"].items():
        values = sorted(
            [point["period_end"][:4], point["value"]] for point in trend["points"]
        )
        first, last = values[0], values[-1]
        # The code states the direction so the model only judges whether it is good or bad.
        catalog[f"trend:{metric}"] = {
            "values": values,
            "cagr": trend["cagr"],
            "change": {
                "from": first,
                "to": last,
                "direction": _direction(first[1], last[1]),
            },
        }
    for chunk in chunks:
        catalog[chunk.id] = chunk.text
    return catalog


def verify_claims(
    analysis: Analysis, catalog: dict[str, Any]
) -> tuple[Analysis, list[str]]:
    """Drop claims that cite no evidence or an id that does not exist, and report each one."""
    warnings = []

    def supported(claims: list[Claim]) -> list[Claim]:
        kept = []
        for claim in claims:
            unknown = [item for item in claim.evidence if item not in catalog]
            if claim.evidence and not unknown:
                kept.append(claim)
            else:
                warnings.append(
                    f"Dropped unsupported claim {claim.statement!r} (unknown: {unknown})"
                )
        return kept

    verified = analysis.model_copy(
        update={
            "summary": supported(analysis.summary),
            "strengths": supported(analysis.strengths),
            "risks": supported(analysis.risks),
        }
    )
    return verified, warnings


def uncited_trends(analysis: Analysis, catalog: dict[str, Any]) -> list[str]:
    """Report trends the Analyst never cited, so a missing story does not pass silently."""
    cited = {
        item
        for claim in analysis.summary + analysis.strengths + analysis.risks
        for item in claim.evidence
    }
    return [
        f"The Analyst did not discuss {key}."
        for key in catalog
        if key.startswith("trend:") and key not in cited
    ]


def analyze(
    llm: Any, financials: dict[str, Any], chunks: list[RiskChunk]
) -> tuple[Analysis, list[str]]:
    """Ask the LLM for an analysis, then keep only claims backed by real evidence ids."""
    excluded = sorted(unreliable_ratios(financials["ratios"]["ratios"]))
    catalog = evidence_catalog(financials, chunks)
    context = {
        "company": financials["profile"],
        "fiscal_year_end": financials["ratios"]["period_end"],
        "data_warnings": financials["ratios"]["warnings"],
        "excluded_figures": excluded,
        "evidence": catalog,
    }
    notes = [
        f"{name} is not shown because one of its inputs is not reported."
        for name in excluded
    ]
    analyst = llm.with_structured_output(
        Analysis, method=STRUCTURED_OUTPUT_METHOD, include_raw=True
    )
    messages = [
        ("system", ANALYST_PROMPT),
        ("human", json.dumps(context, separators=(",", ":"))),
    ]
    for _ in range(2):
        result = analyst.invoke(messages)
        if result["parsed"] is not None:
            analysis, warnings = verify_claims(result["parsed"], catalog)
            # Data notes for the reader come from code, not from the model.
            caveats = financials["ratios"]["warnings"] + notes
            analysis = analysis.model_copy(update={"data_caveats": caveats})
            return analysis, warnings + uncited_trends(analysis, catalog)
    raise ValueError("The Analyst did not return a valid analysis after two attempts")
