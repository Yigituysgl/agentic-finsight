"""Number check: every figure in a written report must match a number in the evidence."""

import math
import re
from collections.abc import Iterable
from typing import Any

NUMBER = re.compile(
    r"(?<![\w.])(?P<value>\d+(?:,\d{3})*(?:\.\d+)?)\s*"
    r"(?P<unit>%|x\b|trillion\b|billion\b|million\b|bn\b|[TBM]\b)?"
)
SCALES = {
    "%": 0.01,
    "trillion": 1e12,
    "t": 1e12,
    "billion": 1e9,
    "bn": 1e9,
    "b": 1e9,
    "million": 1e6,
    "m": 1e6,
}
# Rounding a figure to two or three significant digits stays within this tolerance.
REL_TOLERANCE = 0.01


def find_numbers(text: str) -> list[tuple[str, float]]:
    """Return each figure in the text with its value in base units (1.0 means 100%)."""
    found = []
    for match in NUMBER.finditer(text):
        raw, unit = match["value"], match["unit"]
        value = float(raw.replace(",", ""))
        if unit is None and raw.isdigit() and 1900 <= value <= 2100:
            continue
        scale = SCALES.get((unit or "").lower(), 1.0)
        found.append((match.group(0).strip(), value * scale))
    return found


def evidence_numbers(values: Iterable[Any]) -> list[float]:
    """Collect every number inside the evidence, however deeply it is nested."""
    numbers = []
    for value in values:
        if isinstance(value, bool):
            continue
        if isinstance(value, int | float):
            numbers.append(float(value))
        elif isinstance(value, dict):
            numbers.extend(evidence_numbers(value.values()))
        elif isinstance(value, list):
            numbers.extend(evidence_numbers(value))
    return numbers


def unsupported_numbers(text: str, allowed: list[float]) -> list[str]:
    """List the figures in the text that match no number in the evidence."""
    return [
        raw
        for raw, value in find_numbers(text)
        if not any(
            math.isclose(abs(value), abs(number), rel_tol=REL_TOLERANCE)
            for number in allowed
        )
    ]
