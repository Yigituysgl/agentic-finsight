"""Download 10-K filings and extract the Item 1A risk factors section."""

import re
from pathlib import Path

import httpx
from bs4 import BeautifulSoup

CACHE_DIR = Path("data/filings")
BLOCK_TAGS = ["p", "div", "tr", "li", "table", "h1", "h2", "h3", "h4", "h5", "h6"]

# The heading names both the item and its title. This separates it from page
# headers ("Item 1A") and cross-references ("Item 1A of this Form 10-K").
ITEM_1A_START = re.compile(r"item\s*1a\.?\s*risk\s+factors", re.IGNORECASE)
ITEM_1A_END = re.compile(
    r"item\s*(?:1b\.?\s*unresolved\s+staff\s+comments|1c\.?\s*cybersecurity|2\.?\s*properties)",
    re.IGNORECASE,
)
MIN_SECTION_CHARS = 5_000


def download_filing(url: str, user_agent: str, cache_dir: Path = CACHE_DIR) -> bytes:
    """Return a filing's HTML, downloading it from SEC only on the first request."""
    path = cache_dir / url.rsplit("/", 1)[-1]
    if not path.exists():
        cache_dir.mkdir(parents=True, exist_ok=True)
        response = httpx.get(url, headers={"User-Agent": user_agent}, timeout=60)
        response.raise_for_status()
        path.write_bytes(response.content)
    return path.read_bytes()


def html_to_text(html: bytes) -> str:
    """Convert 10-K HTML to text without splitting words across inline tags."""
    soup = BeautifulSoup(html, "html.parser")
    for br in soup.find_all("br"):
        br.replace_with("\n")
    for tag in soup.find_all(BLOCK_TAGS):
        tag.append("\n")
    for cell in soup.find_all("td"):
        cell.append(" ")
    text = re.sub(r"[ \t\xa0]+", " ", soup.get_text())
    return re.sub(r"\s*\n\s*", "\n", text)


def extract_item_1a(text: str) -> str:
    """Return the Item 1A section, or raise if no plausible section is found.

    The table of contents also lists "Item 1A. Risk Factors", but there the next
    heading follows within a few characters. The real section is the longest
    span from a start heading to the next end heading.
    """
    best = ""
    for start in ITEM_1A_START.finditer(text):
        end = ITEM_1A_END.search(text, start.end())
        if end is None:
            continue
        section = text[start.start() : end.start()].strip()
        if len(section) > len(best):
            best = section
    if len(best) < MIN_SECTION_CHARS:
        raise ValueError("Could not find an Item 1A risk factors section")
    return best
