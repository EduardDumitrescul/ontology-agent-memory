"""SupportAgent tool-calling orchestrator wired to `OntologyMcpTools`."""

from __future__ import annotations

import json
import time

from agent_memory.operational.agent.protocols import (
    DEFAULT_MAX_TURNS,
    AgentMessage,
    AgentRunResult,
    LLMClient,
    ToolCall,
    ToolSpec,
    ToolTrace,
)
from agent_memory.operational.mcp import OntologyMcpTools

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

_SYSTEM_PROMPT_TEMPLATE = (
    "You are an Enterprise IT Support Operations agent grounded in an "
    "operational domain ontology accessed strictly via MCP tools.\n"
    "Rules:\n"
    "1. Always call MCP tools to inspect live state; never invent IDs or metrics.\n"
    "2. Before calling update_incident_status, fetch the latest etag via "
    "get_incident_context. If a 412 conflict occurs, re-read context before retrying.\n"
    "3. If a request asks for governed BI analytics (e.g. 30-day MTTR, tier SLA "
    "breach rates, top P1 rankings, quarterly team escalations) not supported by "
    "the operational MCP tools, state that limitation clearly.\n\n"
    "Ontology Schema (ontology://schema):\n{schema_json}"
)


class SupportAgent:
    """Bounded tool-calling agent executing user prompts via `OntologyMcpTools`."""

    def __init__(
        self,
        llm: LLMClient,
        tools: OntologyMcpTools,
        *,
        max_turns: int = DEFAULT_MAX_TURNS,
    ) -> None:
        if (
            isinstance(max_turns, bool)
            or not isinstance(max_turns, int)
            or max_turns <= 0
        ):
            raise ValueError("max_turns must be a positive integer")
        self._llm = llm
        self._tools = tools
        self._max_turns = max_turns

    def run(self, prompt: str) -> AgentRunResult:
        """Run a multi-turn tool-calling session until the LLM produces an answer."""
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")

        run_start = time.perf_counter()
        system_prompt = _SYSTEM_PROMPT_TEMPLATE.format(
            schema_json=json.dumps(self._tools.get_ontology_schema(), indent=2)
        )
        messages: list[AgentMessage] = [
            AgentMessage(role="system", content=system_prompt),
            AgentMessage(role="user", content=prompt),
        ]

        traces: list[ToolTrace] = []
        store_latency_ms = 0.0
        total_ru = 0.0
        conflict_count = 0

        for turn in range(1, self._max_turns + 1):
            response = self._llm.complete(messages, MCP_TOOL_SPECS)
            model_used = response.model or self._llm.model_name

            if not response.tool_calls:
                return AgentRunResult(
                    answer=response.text,
                    tool_traces=tuple(traces),
                    total_latency_ms=(time.perf_counter() - run_start) * 1000.0,
                    store_latency_ms=store_latency_ms,
                    total_ru=round(total_ru, 2),
                    turns=turn,
                    model=model_used,
                    conflict_count=conflict_count,
                )

            # Stop before executing side-effecting calls if no turn remains to finish.
            if turn == self._max_turns:
                break

            messages.append(
                AgentMessage(
                    role="assistant",
                    content=response.text,
                    tool_calls=response.tool_calls,
                )
            )
            for call in response.tool_calls:
                trace, call_store_ms = self._execute_tool_call(call)
                traces.append(trace)
                store_latency_ms += call_store_ms
                total_ru += trace.ru_charge
                if trace.status == "conflict":
                    conflict_count += 1
                messages.append(
                    AgentMessage(
                        role="tool",
                        content=json.dumps(trace.result),
                        tool_name=call.name,
                        tool_call_id=call.call_id,
                    )
                )

        raise RuntimeError(
            f"SupportAgent exceeded max_turns ({self._max_turns}) "
            "without a final answer"
        )

    def _execute_tool_call(self, call: ToolCall) -> tuple[ToolTrace, float]:
        start = time.perf_counter()
        result = self._tools.dispatch(call.name, call.arguments)
        duration_ms = (time.perf_counter() - start) * 1000.0

        metrics = result.get("metrics")
        ru_charge = 0.0
        store_ms = 0.0
        if isinstance(metrics, dict):
            ru_charge = float(metrics.get("ru_charge", 0.0))
            store_ms = float(metrics.get("latency_ms", 0.0))

        trace = ToolTrace(
            name=call.name,
            arguments=dict(call.arguments),
            result=result,
            duration_ms=duration_ms,
            ru_charge=ru_charge,
            status=str(result.get("status", "unknown")),
        )
        return trace, store_ms
