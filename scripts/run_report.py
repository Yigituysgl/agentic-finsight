"""Run the agent workflow for one ticker and save the analysis and the research note."""

import asyncio
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain.mcp import MCPAdapter
from langchain_groq import ChatGroq

from agentic_finsight.config import ANALYST_MODEL, PLANNER_MODEL, REPORTER_MODEL
from agentic_finsight.filings import load_risk_factors
from agentic_finsight.graph import build_graph
from agentic_finsight.mcp_client import build_transport
from agentic_finsight.rag import open_index
from agentic_finsight.reporter import render_markdown


async def main(ticker: str) -> None:
    load_dotenv()
    user_agent = os.environ["SEC_USER_AGENT"]
    async with MCPAdapter(build_transport()) as adapter:
        tools = {tool.name: tool for tool in await adapter.list_tools()}
        app = build_graph(
            tools=tools,
            index=open_index(),
            planner_llm=ChatGroq(model=PLANNER_MODEL, temperature=0),
            analyst_llm=ChatGroq(model=ANALYST_MODEL, temperature=0),
            reporter_llm=ChatGroq(model=REPORTER_MODEL, temperature=0),
            load_risk_text=lambda url: load_risk_factors(url, user_agent),
        )
        state = await app.ainvoke({"ticker": ticker, "warnings": []})

    output = Path("output")
    analysis_path = output / f"analysis_{ticker.lower()}.json"
    analysis_path.write_text(
        json.dumps(state["analysis"].model_dump(), indent=2), encoding="utf-8"
    )
    notes = state["financials"]["ratios"]["warnings"] + state["warnings"]
    report_path = output / f"report_{ticker.lower()}.md"
    report_path.write_text(render_markdown(state["report"], notes), encoding="utf-8")
    print(f"Saved {analysis_path} and {report_path}")
    print("Evidence chunks:", [chunk.id for chunk in state["evidence"]])
    print("Warnings:", state["warnings"])


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1].upper() if len(sys.argv) > 1 else "MSFT"))
