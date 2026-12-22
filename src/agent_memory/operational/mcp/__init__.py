"""Agent Tool Interface — MCP tools and FastMCP server over `OntologyStore`."""

from agent_memory.operational.mcp.server import (
    MCP_SERVER_NAME,
    McpServerProtocol,
    create_mcp_server,
)
from agent_memory.operational.mcp.tools import ONTOLOGY_SCHEMA_URI, OntologyMcpTools

__all__ = [
    "MCP_SERVER_NAME",
    "McpServerProtocol",
    "ONTOLOGY_SCHEMA_URI",
    "OntologyMcpTools",
    "create_mcp_server",
]
