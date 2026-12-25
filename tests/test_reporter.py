from agentic_finsight.analyst import Analysis, Claim
from agentic_finsight.reporter import (
    Report,
    render_markdown,
    report_figures,
    write_report,
)

ANALYSIS = Analysis(
    summary=[
        Claim(statement="Revenue reached $331.84 B.", evidence=["trend:Revenues"])
    ],
    strengths=[
        Claim(
            statement="Net profit margin is 40.31%.",
            evidence=["ratio:Net profit margin"],
        )
    ],
    risks=[Claim(statement="AI spending may not pay off.", evidence=["risk:10"])],
    data_caveats=[],
)
CATALOG = {
    "trend:Revenues": {
        "values": [["2022", 198270000000.0], ["2026", 331839000000.0]],
        "cagr": 0.1374,
    },
    "ratio:Net profit margin": 0.4031,
    "risk:10": "Our cloud and AI strategy requires significant investment.",
}


def make_report(risks: str) -> Report:
    return Report(
        headline="Microsoft keeps growing",
        overview="Revenue reached $331.84 B.",
        performance="Net profit margin is 40.31%.",
        risks=risks,
    )


GOOD = make_report("AI spending may not pay off.")
BAD = make_report("AI spending may cut margins by 12%.")


class FakeReporterLLM:
    def __init__(self, *reports: Report):
        self.reports = list(reports)
        self.calls = 0
        self.messages = []

    def with_structured_output(self, schema, **kwargs):
        return self

    def invoke(self, messages):
        self.calls += 1
        self.messages.append(messages)
        return {"parsed": self.reports.pop(0), "parsing_error": None, "raw": None}


def test_report_figures_keep_cited_numbers_only():
    figures = report_figures(ANALYSIS, CATALOG)

    assert set(figures) == {"ratio:Net profit margin", "trend:Revenues"}


def test_write_report_returns_a_clean_draft():
    llm = FakeReporterLLM(GOOD)

    report, warnings = write_report(llm, ANALYSIS, CATALOG, "MICROSOFT CORP")

    assert report == GOOD
    assert warnings == []


def test_write_report_retries_with_the_unsupported_figures():
    llm = FakeReporterLLM(BAD, GOOD)

    report, warnings = write_report(llm, ANALYSIS, CATALOG, "MICROSOFT CORP")

    assert report == GOOD
    assert warnings == []
    assert "12%" in llm.messages[1][-1][1]


def test_write_report_falls_back_to_the_template():
    llm = FakeReporterLLM(BAD, BAD)

    report, warnings = write_report(llm, ANALYSIS, CATALOG, "MICROSOFT CORP")

    assert report.headline == "MICROSOFT CORP: financial position and key risks"
    assert report.overview == "Revenue reached $331.84 B."
    assert "12%" in warnings[0]


def test_render_markdown_adds_data_notes():
    text = render_markdown(GOOD, ["ShortTermInvestments is not reported."])

    assert text.startswith("# Microsoft keeps growing\n")
    assert "## Data notes\n\n- ShortTermInvestments is not reported.\n" in text
