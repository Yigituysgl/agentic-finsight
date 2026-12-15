"""Connection settings for the SEC Financial Analyst MCP server."""

import json
import os
from typing import Any

from fastmcp.client.transports import StdioTransport

# Pinned so a server release cannot silently change this application's data.
MCP_PACKAGE = "sec-financial-analyst-mcp@1.1.0"


def build_transport() -> StdioTransport:
    """Launch the server over stdio with the current environment, minus the Groq key."""
    env = {key: value for key, value in os.environ.items() if key != "GROQ_API_KEY"}
    return StdioTransport(command="uvx", args=[MCP_PACKAGE], env=env)


def parse_tool_result(result: Any) -> Any:
    """Decode the JSON payload from an MCP tool result.

    The SEC server returns its data as one JSON document inside a text
    content block, so callers get Python objects instead of raw text.
    """
    if not isinstance(result, list):
        raise TypeError(
            f"Expected a list of content blocks, got {type(result).__name__}"
        )
    texts = [block["text"] for block in result if block.get("type") == "text"]
    if len(texts) != 1:
        raise ValueError(f"Expected exactly one text block, got {len(texts)}")
    return json.loads(texts[0])
