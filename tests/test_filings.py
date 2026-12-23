import pytest

from agentic_finsight.filings import (
    extract_item_1a,
    html_to_text,
    remove_page_furniture,
)


def test_html_to_text_keeps_words_split_across_spans():
    html = b"<p>ITEM 1B. UNRESOLVE<span>D</span> STAFF COMMENTS</p><p>Next</p>"

    lines = html_to_text(html).splitlines()

    assert lines == ["ITEM 1B. UNRESOLVED STAFF COMMENTS", "Next"]


def make_10k(body: str) -> str:
    toc = "Item 1A.\nRisk Factors\n14\nItem 1B.\nUnresolved Staff Comments\n29\n"
    reference = "see Item 1A of this Form 10-K\n"
    return (
        toc
        + reference
        + "ITEM 1A. RISK FACTORS\n"
        + body
        + "\nITEM 1B. UNRESOLVED STAFF COMMENTS\nNone."
    )


def test_extracts_section_body_not_table_of_contents():
    body = "Our business faces risks. " * 300

    section = extract_item_1a(make_10k(body))

    assert section.startswith("ITEM 1A. RISK FACTORS")
    assert "Our business faces risks." in section
    assert "UNRESOLVED" not in section


def test_rejects_filing_without_real_section():
    with pytest.raises(ValueError):
        extract_item_1a(make_10k("Too short."))


def test_removes_repeated_page_furniture():
    risks = [
        "Demand may fall.",
        "Costs may rise.",
        "Rules may change.",
        "Rivals may win.",
    ]
    pages = [
        f"{risk}\n{page}\nPART I\nItem 1A" for page, risk in enumerate(risks, start=14)
    ]

    cleaned = remove_page_furniture("\n".join(pages) + "\nItem 1B, 1C")

    assert cleaned.splitlines() == risks
