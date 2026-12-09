"""Smoke test: a Groq-hosted LLM answers one question using the SEC MCP tools."""

import asyncio

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.mcp import MCPAdapter
from langchain_core.messages import AIMessage
from langchain_groq import ChatGroq

from agentic_finsight.mcp_client import build_transport

MODEL = "openai/gpt-oss-120b"
QUESTION = (
    "What was Microsoft's current ratio in its latest fiscal year? Cite the filing."
)


async def main() -> None:
    load_dotenv()
    llm = ChatGroq(model=MODEL, temperature=0)

    async with MCPAdapter(build_transport()) as adapter:
        tools = await adapter.list_tools()
        agent = create_agent(llm, tools)
        result = await agent.ainvoke(
            {"messages": [{"role": "user", "content": QUESTION}]}
        )

    ai_messages = [m for m in result["messages"] if isinstance(m, AIMessage)]
    for message in ai_messages:
        for call in message.tool_calls:
            print("Tool call:", call["name"], call["args"])

    print("\nAnswer:\n", result["messages"][-1].content)

    usage = [m.usage_metadata for m in ai_messages if m.usage_metadata]
    print("\nLLM calls:", len(usage))
    print("Input tokens:", sum(u["input_tokens"] for u in usage))
    print("Output tokens:", sum(u["output_tokens"] for u in usage))


if __name__ == "__main__":
    asyncio.run(main())
