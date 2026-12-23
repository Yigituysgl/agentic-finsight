"""Extract Item 1A from a ticker's recorded 10-K and print a short summary."""

import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from agentic_finsight.filings import (
    download_filing,
    extract_item_1a,
    html_to_text,
    remove_page_furniture,
)
from agentic_finsight.rag import split_risk_factors


def main(ticker: str) -> None:
    load_dotenv()
    filings_path = Path("tests/fixtures") / ticker.lower() / "filings.json"
    url = json.loads(filings_path.read_text(encoding="utf-8"))[0]["url"]
    html = download_filing(url, os.environ["SEC_USER_AGENT"])
    section = extract_item_1a(html_to_text(html))

    cleaned = remove_page_furniture(section)
    chunks = split_risk_factors(cleaned, ticker, url)

    print(
        f"{ticker}: {len(section):,} -> {len(cleaned):,} characters, {len(chunks)} chunks\n"
    )
    print(cleaned[-400:])
    print("\n--- second chunk ---\n")
    print(chunks[1].text)


if __name__ == "__main__":
    main(sys.argv[1].upper() if len(sys.argv) > 1 else "MSFT")
