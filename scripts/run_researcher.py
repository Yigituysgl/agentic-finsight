"""Run the Researcher end to end for one ticker: figures, risk plan and risk evidence."""

import asyncio
import os
import sys

from dotenv import load_dotenv
from langchain.mcp import MCPAdapter
from langchain_groq import ChatGroq

from agentic_finsight.config import PLANNER_MODEL
from agentic_finsight.filings import (
    download_filing,
    extract_item_1a,
    html_to_text,
    remove_page_furniture,
)
from agentic_finsight.mcp_client import build_transport
from agentic_finsight.rag import collection_name, open_index, split_risk_factors
from agentic_finsight.research import (
    collect_financials,
    find_risk_evidence,
    plan_risk_queries,
)


async def main(ticker: str) -> None:
    load_dotenv()
    async with MCPAdapter(build_transport()) as adapter:
        tools = {tool.name: tool for tool in await adapter.list_tools()}
        financials = await collect_financials(tools, ticker)

    filing = financials["latest_10k"]
    html = download_filing(filing["url"], os.environ["SEC_USER_AGENT"])
    text = remove_page_furniture(extract_item_1a(html_to_text(html)))
    index = open_index()
    name = collection_name(ticker, filing["accession_number"])
    index.index(name, split_risk_factors(text, ticker, filing["url"]))

    llm = ChatGroq(model=PLANNER_MODEL, temperature=0)
    queries, warnings = plan_risk_queries(llm, financials)
    for query in queries:
        print(f"- {query.topic}: {query.reason}\n    query: {query.query}")
    print("Warnings:", warnings)

    evidence = find_risk_evidence(index, name, queries)
    tokens = sum(len(chunk.text) for chunk in evidence) // 4
    print(f"\n{len(evidence)} evidence chunks, about {tokens:,} tokens")
    for chunk in evidence:
        print(f"{chunk.id:>8}  {chunk.text[:120]!r}")


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1].upper() if len(sys.argv) > 1 else "MSFT"))
