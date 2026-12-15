"""Print each SEC MCP tool with its description and input schema."""

import asyncio
import json

from dotenv import load_dotenv
from langchain.mcp import MCPAdapter

from agentic_finsight.mcp_client import build_transport


async def main() -> None:
    load_dotenv()
    async with MCPAdapter(build_transport()) as adapter:
        for tool in await adapter.list_tools():
            print(f"=== {tool.name} ===")
            print(tool.description)
            print(json.dumps(tool.args, indent=2))
            print()


if __name__ == "__main__":
    asyncio.run(main())
