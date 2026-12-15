"""Record real SEC MCP tool responses for one ticker as test fixtures."""

import asyncio
import json
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain.mcp import MCPAdapter

from agentic_finsight.mcp_client import build_transport, parse_tool_result
from agentic_finsight.research import TREND_METRICS


async def main(ticker: str) -> None:
    load_dotenv()
    out_dir = Path("tests/fixtures") / ticker.lower()
    out_dir.mkdir(parents=True, exist_ok=True)

    calls = {
        "profile": ("get_company_profile", {"ticker": ticker}),
        "ratios": ("get_financial_ratios", {"ticker": ticker}),
        "filings": (
            "list_filings",
            {"ticker": ticker, "form_type": "10-K", "limit": 1},
        ),
    }
    for metric in TREND_METRICS:
        calls[f"trend_{metric}"] = (
            "get_metric_trend",
            {"ticker": ticker, "metric": metric, "years": 5},
        )

    async with MCPAdapter(build_transport()) as adapter:
        tools = {tool.name: tool for tool in await adapter.list_tools()}
        for name, (tool_name, args) in calls.items():
            data = parse_tool_result(await tools[tool_name].ainvoke(args))
            text = json.dumps(data, indent=2)
            (out_dir / f"{name}.json").write_text(text, encoding="utf-8")
            print(f"{name}: {len(text):,} characters")


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1].upper() if len(sys.argv) > 1 else "MSFT"))
