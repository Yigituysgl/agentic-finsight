"""Index a ticker's Item 1A and print the best matching chunks for a few risk questions."""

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
from agentic_finsight.rag import collection_name, open_index, split_risk_factors

QUESTIONS = (
    "AI regulation and responsible AI",
    "supply chain and manufacturing disruption",
    "cybersecurity breach",
    "foreign exchange rates and international operations",
)


def main(ticker: str) -> None:
    load_dotenv()
    filings_path = Path("tests/fixtures") / ticker.lower() / "filings.json"
    filing = json.loads(filings_path.read_text(encoding="utf-8"))[0]
    html = download_filing(filing["url"], os.environ["SEC_USER_AGENT"])
    text = remove_page_furniture(extract_item_1a(html_to_text(html)))
    chunks = split_risk_factors(text, ticker, filing["url"])

    index = open_index()
    name = f"{ticker.lower()}-{filing['accession_number']}"
    index.index(name, chunks)

    for question in QUESTIONS:
        print(f"\n=== {question} ===")
        for chunk in index.search(name, question, k=3):
            print(f"{chunk.id:>8}  {chunk.text[:150]!r}")


if __name__ == "__main__":
    main(sys.argv[1].upper() if len(sys.argv) > 1 else "MSFT")
