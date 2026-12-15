import pytest

from agentic_finsight.filings import extract_item_1a, html_to_text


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
