"""Smoke test: start the SEC MCP server and call one tool, without an LLM."""

import asyncio

from dotenv import load_dotenv
from langchain.mcp import MCPAdapter

from agentic_finsight.mcp_client import build_transport


async def main() -> None:
    load_dotenv()
    async with MCPAdapter(build_transport()) as adapter:
        tools = await adapter.list_tools()
        print("Tools:", [tool.name for tool in tools])

        search = next(tool for tool in tools if tool.name == "search_company")
        result = await search.ainvoke({"query": "MSFT", "limit": 1})
        print("search_company:", result)


if __name__ == "__main__":
    asyncio.run(main())
