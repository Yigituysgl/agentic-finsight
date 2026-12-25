"""Reporter agent: writes the research note and proves every figure in it."""

import json
from typing import Any

from pydantic import BaseModel, Field

from agentic_finsight.analyst import Analysis
from agentic_finsight.config import STRUCTURED_OUTPUT_METHOD
from agentic_finsight.fact_check import evidence_numbers, unsupported_numbers

REPORTER_PROMPT = """You write the final equity research note from a verified analysis.
Use only the claims and figures provided. Every number you write must appear in the
figures, rounded to at most two decimals; do not calculate differences, sums or new
percentages. Write counts in words and give no dates other than years. Connect claims
where the evidence supports it, for example a falling margin with heavy investment risks.
Keep a neutral, professional tone and give no investment advice.Free cash flow measures cash generation, not liquidity; describe liquidity only with the
current ratio.Write margins, growth rates and returns as percentages, never as decimals. The headline
and the overview give the big picture in words, covering both the main strength and the
main weakness, with at most one figure each. Detailed figures belong in the performance
and risks sections, and each appears only once there."""


class Report(BaseModel):
    headline: str = Field(
        description=(
            "One sentence that names the company and states the main finding, for "
            "example 'ExampleCo grows revenue while its cash margin narrows'"
        )
    )
    overview: str = Field(
        description="Two or three sentences on the overall position, strengths and weaknesses"
    )
    performance: str = Field(
        description="One paragraph on growth, profitability and cash"
    )
    risks: str = Field(description="One paragraph on the main risks")


def report_figures(analysis: Analysis, catalog: dict[str, Any]) -> dict[str, Any]:
    """Collect the numeric evidence cited by the verified claims."""
    cited = {
        item
        for claim in analysis.summary + analysis.strengths + analysis.risks
        for item in claim.evidence
    }
    return {key: catalog[key] for key in sorted(cited) if not key.startswith("risk:")}


def report_text(report: Report) -> str:
    return f"{report.headline}\n{report.overview}\n{report.performance}\n{report.risks}"


def template_report(analysis: Analysis, company: str) -> Report:
    """Build the note from verified claims alone, used when the LLM draft fails the check."""
    return Report(
        headline=f"{company}: financial position and key risks",
        overview=" ".join(claim.statement for claim in analysis.summary),
        performance=" ".join(claim.statement for claim in analysis.strengths),
        risks=" ".join(claim.statement for claim in analysis.risks),
    )


def write_report(
    llm: Any, analysis: Analysis, catalog: dict[str, Any], company: str
) -> tuple[Report, list[str]]:
    """Ask the LLM for the note; retry once with feedback, then fall back to the template."""
    figures = report_figures(analysis, catalog)
    allowed = evidence_numbers(figures.values())
    reporter = llm.with_structured_output(
        Report, method=STRUCTURED_OUTPUT_METHOD, include_raw=True
    )
    context = {
        "company": company,
        "analysis": analysis.model_dump(),
        "figures": figures,
    }
    messages = [
        ("system", REPORTER_PROMPT),
        ("human", json.dumps(context, separators=(",", ":"))),
    ]
    problem = "no valid output"
    for _ in range(2):
        report = reporter.invoke(messages)["parsed"]
        if report is None:
            problem = "no valid output"
            continue
        unsupported = unsupported_numbers(report_text(report), allowed)
        if not unsupported:
            return report, []
        problem = f"unsupported figures {unsupported}"
        messages = messages + [
            ("ai", report.model_dump_json()),
            (
                "human",
                (
                    f"These figures are not in the evidence: {unsupported}. "
                    "Rewrite the note without them."
                ),
            ),
        ]
    warning = f"Reporter failed the number check ({problem}); used the template report."
    return template_report(analysis, company), [warning]


def render_markdown(report: Report, notes: list[str]) -> str:
    """Lay the note out as Markdown, with data notes written by code at the end."""
    lines = [
        f"# {report.headline}",
        "",
        "## Overview",
        "",
        report.overview,
        "",
        "## Performance",
        "",
        report.performance,
        "",
        "## Risks",
        "",
        report.risks,
    ]
    if notes:
        lines += ["", "## Data notes", ""] + [f"- {note}" for note in notes]
    return "\n".join(lines) + "\n"
