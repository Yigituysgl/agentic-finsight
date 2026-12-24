"""Analyst agent: turns collected figures and risk evidence into claims tied to evidence ids."""

import json
from typing import Any

from pydantic import BaseModel, Field

from agentic_finsight.rag import RiskChunk
from agentic_finsight.config import STRUCTURED_OUTPUT_METHOD

ANALYST_PROMPT = """You are an equity analyst writing for a busy reader.
Use only the figures and risk excerpts provided. Every claim must cite at least one evidence
id from the input, for example "ratio:Net debt", "trend:FreeCashFlowMargin" or "risk:10".
Do not calculate new numbers; quote figures as given. When a figure has a data warning,
say so instead of drawing a firm conclusion from it. Debt to equity and return on equity
can be inflated by share buybacks, so judge leverage with net debt and net debt to free
cash flow."""


class Claim(BaseModel):
    statement: str = Field(
        description="One analytical sentence that quotes figures as given"
    )
    evidence: list[str] = Field(
        description="Evidence ids from the input that support the sentence"
    )


class Analysis(BaseModel):
    summary: str = Field(
        description="Two or three sentences on the company's financial position"
    )
    strengths: list[Claim] = Field(description="Up to four strengths")
    risks: list[Claim] = Field(
        description="Up to five risks, combining figures and risk excerpts"
    )
    data_caveats: list[str] = Field(
        description="Data warnings the reader must know about"
    )


def evidence_catalog(
    financials: dict[str, Any], chunks: list[RiskChunk]
) -> dict[str, Any]:
    """Give every figure and risk excerpt an id that the Analyst can cite."""
    catalog: dict[str, Any] = {
        f"ratio:{ratio['name']}": ratio["value"]
        for ratio in financials["ratios"]["ratios"]
    }
    for metric, trend in financials["trends"].items():
        values = [
            [point["period_end"][:4], point["value"]] for point in trend["points"]
        ]
        catalog[f"trend:{metric}"] = {"values": values, "cagr": trend["cagr"]}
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
            "strengths": supported(analysis.strengths),
            "risks": supported(analysis.risks),
        }
    )
    return verified, warnings


def analyze(
    llm: Any, financials: dict[str, Any], chunks: list[RiskChunk]
) -> tuple[Analysis, list[str]]:
    """Ask the LLM for an analysis, then keep only claims backed by real evidence ids."""
    catalog = evidence_catalog(financials, chunks)
    context = {
        "company": financials["profile"],
        "fiscal_year_end": financials["ratios"]["period_end"],
        "data_warnings": financials["ratios"]["warnings"],
        "evidence": catalog,
    }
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
            return verify_claims(result["parsed"], catalog)
    raise ValueError("The Analyst did not return a valid analysis after two attempts")
