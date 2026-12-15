"""Extract Item 1A from a ticker's recorded 10-K and print a short summary."""

import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from agentic_finsight.filings import download_filing, extract_item_1a, html_to_text


def main(ticker: str) -> None:
    load_dotenv()
    filings_path = Path("tests/fixtures") / ticker.lower() / "filings.json"
    url = json.loads(filings_path.read_text(encoding="utf-8"))[0]["url"]
    html = download_filing(url, os.environ["SEC_USER_AGENT"])
    section = extract_item_1a(html_to_text(html))

    print(f"{ticker}: {len(section):,} characters in Item 1A\n")
    print(section[:400])
    print("\n[...]\n")
    print(section[-400:])


if __name__ == "__main__":
    main(sys.argv[1].upper() if len(sys.argv) > 1 else "MSFT")
