"""Static JSON-schema MCP tool specifications exposed to `SupportAgent`."""

from __future__ import annotations

from agent_memory.operational.agent.protocols import ToolSpec

MCP_TOOL_SPECS: tuple[ToolSpec, ...] = (
    ToolSpec(
        name="get_incident_context",
        description=(
            "Fetch incident details, _etag, service, SLA, SLA response state, "
            "direct impacted customers, and recent actions."
        ),
        parameters={
            "type": "object",
            "properties": {
                "incident_id": {"type": "string"},
                "as_of": {
                    "type": "string",
                    "description": "Optional tz-aware ISO-8601 timestamp (e.g. Z).",
                },
            },
            "required": ["incident_id"],
        },
    ),
    ToolSpec(
        name="list_active_incidents",
        description=(
            "List all non-RESOLVED incidents with current _etags, oldest first."
        ),
        parameters={"type": "object", "properties": {}, "required": []},
    ),
    ToolSpec(
        name="traverse_dependencies",
        description=(
            "Walk upstream and/or downstream service dependencies, impacted "
            "customers, and linked incidents."
        ),
        parameters={
            "type": "object",
            "properties": {
                "service_id": {"type": "string"},
                "depth": {"type": "integer"},
                "direction": {
                    "type": "string",
                    "enum": ["upstream", "downstream", "both"],
                },
            },
            "required": ["service_id"],
        },
    ),
    ToolSpec(
        name="find_runbooks",
        description=(
            "Search a service's runbooks by symptoms using hybrid vector + "
            "lexical similarity."
        ),
        parameters={
            "type": "object",
            "properties": {
                "service_id": {"type": "string"},
                "symptom_query": {"type": "string"},
                "top_k": {"type": "integer"},
            },
            "required": ["service_id", "symptom_query"],
        },
    ),
    ToolSpec(
        name="log_agent_action",
        description="Append an immutable episodic AgentAction record to an incident.",
        parameters={
            "type": "object",
            "properties": {
                "incident_id": {"type": "string"},
                "action_type": {
                    "type": "string",
                    "enum": ["DIAGNOSE", "MITIGATE", "ESCALATE", "NOTE"],
                },
                "summary": {"type": "string"},
                "outcome": {"type": "string"},
                "agent_id": {"type": "string"},
                "executed_at": {"type": "string"},
            },
            "required": ["incident_id", "action_type", "summary", "outcome"],
        },
    ),
    ToolSpec(
        name="update_incident_status",
        description=(
            "Update an incident's status using optimistic _etag concurrency "
            "(returns HTTP 412 conflict on stale etag)."
        ),
        parameters={
            "type": "object",
            "properties": {
                "incident_id": {"type": "string"},
                "new_status": {
                    "type": "string",
                    "enum": ["OPEN", "INVESTIGATING", "MITIGATED", "RESOLVED"],
                },
                "etag": {"type": "string"},
                "resolved_at": {
                    "type": "string",
                    "description": "Required tz-aware ISO-8601 timestamp for RESOLVED.",
                },
            },
            "required": ["incident_id", "new_status", "etag"],
        },
    ),
)
