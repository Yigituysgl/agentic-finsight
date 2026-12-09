"""Connection settings for the SEC Financial Analyst MCP server."""

import os

from fastmcp.client.transports import StdioTransport

# Pinned so a server release cannot silently change this application's data.
MCP_PACKAGE = "sec-financial-analyst-mcp@1.1.0"


def build_transport() -> StdioTransport:
    """Launch the server over stdio with the current environment, minus the Groq key."""
    env = {key: value for key, value in os.environ.items() if key != "GROQ_API_KEY"}
    return StdioTransport(command="uvx", args=[MCP_PACKAGE], env=env)
