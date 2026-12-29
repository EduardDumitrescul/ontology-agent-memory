"""FastMCP server adapter exposing `OntologyMcpTools` and `ontology://schema`."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any, Protocol

from agent_memory.operational.mcp.tools import ONTOLOGY_SCHEMA_URI, OntologyMcpTools
from agent_memory.operational.store import (
    DEFAULT_AGENT_ID,
    DEFAULT_RUNBOOK_TOP_K,
    DEFAULT_TRAVERSAL_DEPTH,
    OntologyStore,
    TraversalDirection,
)

MCP_SERVER_NAME = "ontology-operational-memory"


class McpServerProtocol(Protocol):
    """Minimal FastMCP-compatible registration contract for tools and resources."""

    def tool(self) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """Decorator registering a callable as an MCP tool."""
        ...

    def resource(
        self, uri: str, *, mime_type: str | None = None
    ) -> Callable[[Callable[[], str]], Callable[[], str]]:
        """Decorator registering a zero-arg callable as an MCP resource."""
        ...


def create_mcp_server(
    store: OntologyStore,
    *,
    server_name: str = MCP_SERVER_NAME,
    server_factory: Callable[[str], McpServerProtocol] | None = None,
) -> McpServerProtocol:
    """Create and configure a FastMCP server over an `OntologyStore` backend.

    Imports `fastmcp` lazily so offline unit tests can inject a lightweight
    `server_factory` fake without requiring external packages.
    """
    if not isinstance(server_name, str) or not server_name.strip():
        raise ValueError("server_name must be a non-empty string")
    factory = server_factory if server_factory is not None else _load_fastmcp_factory()
    server = factory(server_name)
    tools = OntologyMcpTools(store)

    @server.tool()
    def get_incident_context(
        incident_id: str, as_of: str | None = None
    ) -> dict[str, Any]:
        """Fetch incident, _etag, service, SLA, customers, and actions.

        Optional `as_of` accepts a timezone-aware ISO-8601 timestamp (e.g. Z).
        """
        return tools.get_incident_context(incident_id, as_of=as_of)

    @server.tool()
    def list_active_incidents() -> dict[str, Any]:
        """List all non-RESOLVED incidents with current _etags, oldest first."""
        return tools.list_active_incidents()

    @server.tool()
    def traverse_dependencies(
        service_id: str,
        depth: int = DEFAULT_TRAVERSAL_DEPTH,
        direction: TraversalDirection = "both",
    ) -> dict[str, Any]:
        """Walk upstream/downstream service dependencies and linked incidents."""
        return tools.traverse_dependencies(
            service_id, depth=depth, direction=direction
        )

    @server.tool()
    def find_runbooks(
        service_id: str,
        symptom_query: str,
        top_k: int = DEFAULT_RUNBOOK_TOP_K,
    ) -> dict[str, Any]:
        """Search a service's runbooks by symptoms using hybrid similarity."""
        return tools.find_runbooks(service_id, symptom_query, top_k=top_k)

    @server.tool()
    def log_agent_action(
        incident_id: str,
        action_type: str,
        summary: str,
        outcome: str,
        agent_id: str = DEFAULT_AGENT_ID,
        executed_at: str | None = None,
    ) -> dict[str, Any]:
        """Append an immutable AgentAction (`DIAGNOSE|MITIGATE|ESCALATE|NOTE`).

        Optional `executed_at` accepts a timezone-aware ISO-8601 timestamp.
        """
        return tools.log_agent_action(
            incident_id,
            action_type,
            summary,
            outcome,
            agent_id=agent_id,
            executed_at=executed_at,
        )

    @server.tool()
    def update_incident_status(
        incident_id: str,
        new_status: str,
        etag: str,
        resolved_at: str | None = None,
    ) -> dict[str, Any]:
        """Update status (`OPEN|INVESTIGATING|MITIGATED|RESOLVED`) with `_etag`.

        `RESOLVED` requires a timezone-aware ISO-8601 `resolved_at` timestamp.
        """
        return tools.update_incident_status(
            incident_id, new_status, etag, resolved_at=resolved_at
        )

    @server.resource(ONTOLOGY_SCHEMA_URI, mime_type="application/json")
    def ontology_schema() -> str:
        """Expose canonical ontology entity types, relationships, and enums."""
        return json.dumps(tools.get_ontology_schema(), indent=2)

    return server


def _load_fastmcp_factory() -> Callable[[str], McpServerProtocol]:
    try:
        from fastmcp import FastMCP  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "fastmcp is required to instantiate the live MCP server; "
            "install it with `pip install fastmcp`."
        ) from exc
    return FastMCP


if __name__ == "__main__":
    from agent_memory.data.generator import DEFAULT_REFERENCE_TIME, generate_dataset
    from agent_memory.operational.store import LocalCosmosStore

    local_store = LocalCosmosStore()
    local_store.load_dataset(generate_dataset(), DEFAULT_REFERENCE_TIME)
    server_instance: Any = create_mcp_server(local_store)
    server_instance.run()
