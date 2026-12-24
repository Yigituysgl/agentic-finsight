import pytest

from agentic_finsight.fact_check import (
    evidence_numbers,
    find_numbers,
    unsupported_numbers,
)


def test_find_numbers_reads_units_and_skips_years():
    text = "In 2026 revenue reached $331.84 B, margin 20.19% and coverage 50.88x."

    found = find_numbers(text)

    assert [raw for raw, _ in found] == ["331.84 B", "20.19%", "50.88x"]
    assert [value for _, value in found] == pytest.approx([331.84e9, 0.2019, 50.88])


def test_unsupported_numbers_allow_rounding_and_flag_new_figures():
    allowed = evidence_numbers([{"value": 0.2019}, [["2022", 198270000000.0]], 50.8807])
    text = (
        "Margin fell to 20.2%, revenue was $198 billion, coverage 50.9x, "
        "but growth was 25%."
    )

    assert unsupported_numbers(text, allowed) == ["25%"]
