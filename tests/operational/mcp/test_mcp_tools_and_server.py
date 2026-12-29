"""Unit and integration tests for OntologyMcpTools and FastMCP server wiring."""

from __future__ import annotations

import json
import sys
import typing
from collections.abc import Callable
from typing import Any

import pytest
from helpers import BASE_TIME, make_mini_dataset

from agent_memory.data.ground_truth import CONFLICT_HTTP_STATUS
from agent_memory.operational.mcp import (
    MCP_SERVER_NAME,
    ONTOLOGY_SCHEMA_URI,
    OntologyMcpTools,
    create_mcp_server,
)
from agent_memory.operational.store import LocalCosmosStore


class _FakeMcpServer:
    """In-memory fake mimicking FastMCP's `@tool()` and `@resource()` decorators."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.tools: dict[str, Callable[..., Any]] = {}
        self.resources: dict[str, Callable[[], str]] = {}
        self.resource_mime_types: dict[str, str | None] = {}

    def tool(self) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            self.tools[fn.__name__] = fn
            return fn

        return decorator

    def resource(
        self, uri: str, *, mime_type: str | None = None
    ) -> Callable[[Callable[[], str]], Callable[[], str]]:
        def decorator(fn: Callable[[], str]) -> Callable[[], str]:
            self.resources[uri] = fn
            self.resource_mime_types[uri] = mime_type
            return fn

        return decorator


@pytest.fixture
def tools() -> OntologyMcpTools:
    """Provide OntologyMcpTools backed by a seeded LocalCosmosStore."""
    store = LocalCosmosStore()
    store.load_dataset(make_mini_dataset(), BASE_TIME)
    return OntologyMcpTools(store)


class TestOntologySchemaResource:
    def test_schema_contains_entities_relationships_enums_and_tools(
        self, tools: OntologyMcpTools
    ) -> None:
        schema = tools.get_ontology_schema()
        serialized = json.dumps(schema)

        assert schema["uri"] == ONTOLOGY_SCHEMA_URI
        assert "Incident" in schema["entities"]
        assert "Service" in schema["entities"]
        assert "Incident -> Service (impacts)" in schema["relationships"]
        assert "ActionType" in schema["enums"]
        assert set(schema["tools"]) == {
            "get_incident_context",
            "list_active_incidents",
            "traverse_dependencies",
            "find_runbooks",
            "log_agent_action",
            "update_incident_status",
        }
        assert json.loads(serialized) == schema


class TestReadTools:
    def test_get_incident_context_returns_json_serializable_snapshot(
        self, tools: OntologyMcpTools
    ) -> None:
        payload = tools.get_incident_context("inc-breach")

        assert payload["status"] == "ok"
        assert payload["incident"]["incident_id"] == "inc-breach"
        assert payload["etag"].strip()
        assert payload["service"]["service_id"] == "svc-core"
        assert payload["sla"]["sla_id"] == "sla-ent"
        assert payload["sla_response_state"] == "BREACHED"
        assert [c["customer_id"] for c in payload["impacted_customers"]] == ["c-ent"]
        assert [a["action_id"] for a in payload["recent_actions"]] == ["a-2"]
        assert payload["metrics"]["cross_partition"] is False
        assert json.loads(json.dumps(payload)) == payload

    @pytest.mark.parametrize(
        "as_of",
        ["2026-12-01T11:51:00Z", "2026-12-01T13:51:00+02:00"],
    )
    def test_get_incident_context_accepts_tz_aware_iso_as_of(
        self, tools: OntologyMcpTools, as_of: str
    ) -> None:
        # inc-breach opened at 11:48Z; 3m elapsed vs 10m SLA -> WITHIN_TARGET
        payload = tools.get_incident_context("inc-breach", as_of=as_of)

        assert payload["status"] == "ok"
        assert payload["elapsed_min"] == pytest.approx(3.0)
        assert payload["sla_response_state"] == "WITHIN_TARGET"

    def test_list_active_incidents_returns_ordered_records_with_etags(
        self, tools: OntologyMcpTools
    ) -> None:
        payload = tools.list_active_incidents()

        assert payload["status"] == "ok"
        assert [i["incident_id"] for i in payload["incidents"]] == [
            "inc-approach",
            "inc-breach",
        ]
        assert all(i["etag"].strip() for i in payload["incidents"])
        assert payload["metrics"]["cross_partition"] is True

    def test_traverse_dependencies_returns_graph_customers_and_incidents(
        self, tools: OntologyMcpTools
    ) -> None:
        payload = tools.traverse_dependencies(
            "svc-core", depth=5, direction="downstream"
        )

        assert payload["status"] == "ok"
        assert payload["root_service_id"] == "svc-core"
        assert payload["upstream_service_ids"] == []
        assert payload["downstream_service_ids"] == ["svc-edge", "svc-mid"]
        assert [c["customer_id"] for c in payload["impacted_customers"]] == [
            "c-ent",
            "c-std",
        ]
        assert [i["incident_id"] for i in payload["linked_incidents"]] == [
            "inc-approach",
            "inc-hist-mid",
            "inc-old-edge",
        ]
        assert json.loads(json.dumps(payload)) == payload

    def test_find_runbooks_returns_ranked_matches_and_scores(
        self, tools: OntologyMcpTools
    ) -> None:
        payload = tools.find_runbooks("svc-core", "503", top_k=2)

        assert payload["status"] == "ok"
        assert payload["service_id"] == "svc-core"
        assert len(payload["matches"]) == 1
        match = payload["matches"][0]
        assert match["runbook"]["runbook_id"] == "rb-core"
        assert 0.0 <= match["score"] <= 1.0
        assert payload["metrics"]["cross_partition"] is False


class TestWriteToolsAndConflictHandling:
    def test_log_agent_action_persists_action_and_returns_serialized_record(
        self, tools: OntologyMcpTools
    ) -> None:
        payload = tools.log_agent_action(
            "inc-breach",
            "MITIGATE",
            "Restarted auth pods",
            "SUCCESS",
            agent_id="agent-ops-1",
            executed_at="2026-12-01T12:02:00Z",
        )
        ctx = tools.get_incident_context(
            "inc-breach", as_of="2026-12-01T12:03:00Z"
        )

        assert payload["status"] == "ok"
        assert payload["action"]["action_type"] == "MITIGATE"
        assert payload["action"]["agent_id"] == "agent-ops-1"
        assert payload["metrics"]["cross_partition"] is False
        assert ctx["recent_actions"][-1] == payload["action"]

    def test_update_incident_status_returns_412_on_stale_etag_and_allows_retry(
        self, tools: OntologyMcpTools
    ) -> None:
        agent_a_etag = tools.get_incident_context("inc-breach")["etag"]
        agent_b_etag = tools.get_incident_context("inc-breach")["etag"]

        ok_res = tools.update_incident_status(
            "inc-breach", "MITIGATED", agent_a_etag
        )
        conflict_res = tools.update_incident_status(
            "inc-breach", "INVESTIGATING", agent_b_etag
        )

        assert ok_res["status"] == "ok"
        assert ok_res["incident"]["status"] == "MITIGATED"
        assert ok_res["etag"] != agent_a_etag

        assert conflict_res["status"] == "conflict"
        assert conflict_res["http_status"] == CONFLICT_HTTP_STATUS
        assert conflict_res["error"] == "CONCURRENCY_CONFLICT"
        assert conflict_res["incident_id"] == "inc-breach"
        assert conflict_res["expected_etag"] == agent_b_etag
        assert conflict_res["actual_etag"] == ok_res["etag"]
        assert conflict_res["hint"]

        refreshed_etag = tools.get_incident_context("inc-breach")["etag"]
        retry_res = tools.update_incident_status(
            "inc-breach",
            "RESOLVED",
            refreshed_etag,
            resolved_at="2026-12-01T12:05:00Z",
        )
        assert retry_res["status"] == "ok"
        assert retry_res["incident"]["status"] == "RESOLVED"

    def test_update_incident_status_resolves_with_iso_timestamp(
        self, tools: OntologyMcpTools
    ) -> None:
        etag = tools.get_incident_context("inc-breach")["etag"]

        payload = tools.update_incident_status(
            "inc-breach",
            "RESOLVED",
            etag,
            resolved_at="2026-12-01T12:05:00Z",
        )

        assert payload["status"] == "ok"
        assert payload["incident"]["status"] == "RESOLVED"
        assert payload["incident"]["resolved_at"] == "2026-12-01T12:05:00+00:00"


class TestStructuredErrorPayloadsAndDispatch:
    @pytest.mark.parametrize(
        ("tool_name", "args", "entity_type", "entity_id"),
        [
            (
                "get_incident_context",
                {"incident_id": "inc-missing"},
                "Incident",
                "inc-missing",
            ),
            (
                "traverse_dependencies",
                {"service_id": "svc-missing"},
                "Service",
                "svc-missing",
            ),
            (
                "find_runbooks",
                {"service_id": "svc-missing", "symptom_query": "503"},
                "Service",
                "svc-missing",
            ),
            (
                "log_agent_action",
                {
                    "incident_id": "inc-missing",
                    "action_type": "NOTE",
                    "summary": "Note",
                    "outcome": "LOGGED",
                },
                "Incident",
                "inc-missing",
            ),
            (
                "update_incident_status",
                {
                    "incident_id": "inc-missing",
                    "new_status": "MITIGATED",
                    "etag": '"v1"',
                },
                "Incident",
                "inc-missing",
            ),
        ],
    )
    def test_unknown_entity_returns_structured_404_payload(
        self,
        tools: OntologyMcpTools,
        tool_name: str,
        args: dict[str, Any],
        entity_type: str,
        entity_id: str,
    ) -> None:
        payload = tools.dispatch(tool_name, args)

        assert payload["status"] == "not_found"
        assert payload["http_status"] == 404
        assert payload["error"] == "ENTITY_NOT_FOUND"
        assert payload["entity_type"] == entity_type
        assert payload["entity_id"] == entity_id

    @pytest.mark.parametrize(
        ("tool_name", "args"),
        [
            ("get_incident_context", {"incident_id": ""}),
            ("get_incident_context", {"incident_id": 123}),
            (
                "get_incident_context",
                {"incident_id": "inc-breach", "as_of": "not-a-timestamp"},
            ),
            (
                "get_incident_context",
                {"incident_id": "inc-breach", "as_of": "2026-12-01T12:00:00"},
            ),
            (
                "get_incident_context",
                {"incident_id": "inc-breach", "as_of": "2026-12-01T11:00:00Z"},
            ),
            ("traverse_dependencies", {"service_id": "svc-core", "depth": 0}),
            ("traverse_dependencies", {"service_id": "svc-core", "depth": True}),
            ("traverse_dependencies", {"service_id": "svc-core", "depth": "2"}),
            ("traverse_dependencies", {"service_id": "svc-core", "direction": "up"}),
            (
                "traverse_dependencies",
                {"service_id": "svc-core", "direction": ["both"]},
            ),
            ("find_runbooks", {"service_id": "svc-core", "symptom_query": 503}),
            (
                "find_runbooks",
                {"service_id": "svc-core", "symptom_query": "503", "top_k": 0},
            ),
            (
                "find_runbooks",
                {"service_id": "svc-core", "symptom_query": "503", "top_k": True},
            ),
            (
                "find_runbooks",
                {"service_id": "svc-core", "symptom_query": "503", "top_k": "3"},
            ),
            (
                "log_agent_action",
                {
                    "incident_id": "inc-breach",
                    "action_type": "mitigate",
                    "summary": "Lowercase rejected",
                    "outcome": "OK",
                },
            ),
            (
                "log_agent_action",
                {
                    "incident_id": "inc-breach",
                    "action_type": 42,
                    "summary": "Non-str rejected",
                    "outcome": "OK",
                },
            ),
            (
                "log_agent_action",
                {
                    "incident_id": "inc-breach",
                    "action_type": "NOTE",
                    "summary": "Bad ts",
                    "outcome": "OK",
                    "executed_at": "   ",
                },
            ),
            (
                "update_incident_status",
                {
                    "incident_id": "inc-breach",
                    "new_status": "CLOSED",
                    "etag": '"v1"',
                },
            ),
            (
                "update_incident_status",
                {
                    "incident_id": "inc-breach",
                    "new_status": "RESOLVED",
                    "etag": '"v1"',
                },
            ),
            (
                "update_incident_status",
                {
                    "incident_id": "inc-breach",
                    "new_status": "MITIGATED",
                    "etag": '"v1"',
                    "resolved_at": "2026-12-01T12:05:00Z",
                },
            ),
            (
                "update_incident_status",
                {
                    "incident_id": "inc-breach",
                    "new_status": "RESOLVED",
                    "etag": '"v1"',
                    "resolved_at": "2026-12-01T11:00:00Z",
                },
            ),
            (
                "update_incident_status",
                {
                    "incident_id": "inc-breach",
                    "new_status": "MITIGATED",
                    "etag": '"v1"',
                    "extra_arg": True,
                },
            ),
            ("get_incident_context", {}),
        ],
    )
    def test_invalid_inputs_return_structured_400_payload(
        self, tools: OntologyMcpTools, tool_name: str, args: dict[str, Any]
    ) -> None:
        payload = tools.dispatch(tool_name, args)

        assert payload["status"] == "invalid_input"
        assert payload["http_status"] == 400
        assert payload["error"] == "INVALID_INPUT"

    def test_dispatch_handles_zero_arg_tool(self, tools: OntologyMcpTools) -> None:
        ok = tools.dispatch("list_active_incidents")

        assert ok["status"] == "ok"

    def test_dispatch_returns_unknown_tool_for_unregistered_name(
        self, tools: OntologyMcpTools
    ) -> None:
        unknown = tools.dispatch("drop_database", {})

        assert unknown["status"] == "invalid_input"
        assert unknown["http_status"] == 400
        assert unknown["error"] == "UNKNOWN_TOOL"

    @pytest.mark.parametrize(
        ("tool_name", "arguments"),
        [
            (["get_incident_context"], {}),
            (123, {}),
            ("get_incident_context", ["inc-breach"]),
            ("get_incident_context", 42),
        ],
    )
    def test_dispatch_rejects_malformed_tool_name_or_arguments(
        self, tools: OntologyMcpTools, tool_name: Any, arguments: Any
    ) -> None:
        payload = tools.dispatch(tool_name, arguments)

        assert payload["status"] == "invalid_input"
        assert payload["http_status"] == 400
        assert payload["error"] == "INVALID_INPUT"


class TestCreateMcpServer:
    def test_registers_and_executes_all_tools_and_schema_resource(self) -> None:
        store = LocalCosmosStore()
        store.load_dataset(make_mini_dataset(), BASE_TIME)

        server = create_mcp_server(store, server_factory=_FakeMcpServer)
        assert isinstance(server, _FakeMcpServer)

        assert server.name == MCP_SERVER_NAME
        assert set(server.tools.keys()) == {
            "get_incident_context",
            "list_active_incidents",
            "traverse_dependencies",
            "find_runbooks",
            "log_agent_action",
            "update_incident_status",
        }
        assert set(server.resources.keys()) == {ONTOLOGY_SCHEMA_URI}
        assert server.resource_mime_types[ONTOLOGY_SCHEMA_URI] == "application/json"

        schema = json.loads(server.resources[ONTOLOGY_SCHEMA_URI]())
        ctx = server.tools["get_incident_context"]("inc-breach")
        active = server.tools["list_active_incidents"]()
        graph = server.tools["traverse_dependencies"](
            "svc-core", depth=3, direction="downstream"
        )
        runbooks = server.tools["find_runbooks"]("svc-core", "503", top_k=1)
        action = server.tools["log_agent_action"](
            "inc-breach", "MITIGATE", "Restarted pods", "SUCCESS"
        )
        updated = server.tools["update_incident_status"](
            "inc-breach", "MITIGATED", ctx["etag"]
        )

        assert schema["uri"] == ONTOLOGY_SCHEMA_URI
        assert ctx["status"] == "ok"
        assert active["status"] == "ok"
        assert graph["downstream_service_ids"] == ["svc-edge", "svc-mid"]
        assert runbooks["matches"][0]["runbook"]["runbook_id"] == "rb-core"
        assert action["status"] == "ok"
        assert updated["incident"]["status"] == "MITIGATED"

    @pytest.mark.parametrize(
        "tool_name",
        [
            "get_incident_context",
            "list_active_incidents",
            "traverse_dependencies",
            "find_runbooks",
            "log_agent_action",
            "update_incident_status",
        ],
    )
    def test_registered_tool_annotations_resolve_for_schema_generation(
        self, tool_name: str
    ) -> None:
        store = LocalCosmosStore()
        server = create_mcp_server(store, server_factory=_FakeMcpServer)
        assert isinstance(server, _FakeMcpServer)

        hints = typing.get_type_hints(server.tools[tool_name])

        assert "return" in hints

    @pytest.mark.parametrize("bad_name", ["", "   ", 123])
    def test_create_mcp_server_rejects_invalid_server_name(
        self, bad_name: Any
    ) -> None:
        store = LocalCosmosStore()

        with pytest.raises(ValueError, match="server_name"):
            create_mcp_server(
                store, server_name=bad_name, server_factory=_FakeMcpServer
            )

    def test_raises_clear_runtime_error_when_fastmcp_is_unavailable(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store = LocalCosmosStore()
        monkeypatch.setitem(sys.modules, "fastmcp", None)

        with pytest.raises(RuntimeError, match="fastmcp"):
            create_mcp_server(store)
