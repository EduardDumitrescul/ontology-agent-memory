"""Unit and integration tests for SupportAgent and MCP_TOOL_SPECS."""

from __future__ import annotations

import inspect
import json
from collections.abc import Sequence
from typing import Any

import pytest
from helpers import BASE_TIME, make_mini_dataset
from operational.agent.fakes import FailingLLMClient, ScriptedLLMClient

from agent_memory.data.models import IncidentStatus
from agent_memory.operational.agent import (
    MCP_TOOL_SPECS,
    AgentMessage,
    FallbackLLMClient,
    LLMProviderError,
    LLMResponse,
    SupportAgent,
    ToolCall,
    ToolSpec,
)
from agent_memory.operational.mcp import ONTOLOGY_SCHEMA_URI, OntologyMcpTools
from agent_memory.operational.store import LocalCosmosStore


class _NullMetricsTools(OntologyMcpTools):
    """Fake MCP tools returning None values inside `metrics` to test null guard."""

    def dispatch(
        self, tool_name: str, arguments: Any = None
    ) -> dict[str, Any]:
        payload = super().dispatch(tool_name, arguments)
        payload["metrics"] = {"ru_charge": None, "latency_ms": None}
        return payload


class TestSupportAgent:
    def test_tool_specs_match_mcp_schema_tools_one_to_one(self) -> None:
        store = LocalCosmosStore()
        store.load_dataset(make_mini_dataset(), BASE_TIME)
        tools = OntologyMcpTools(store)

        assert [spec.name for spec in MCP_TOOL_SPECS] == tools.get_ontology_schema()[
            "tools"
        ]

    @pytest.mark.parametrize("spec", MCP_TOOL_SPECS, ids=lambda s: s.name)
    def test_tool_spec_parameters_match_mcp_handler_signature(
        self, spec: ToolSpec
    ) -> None:
        tools = OntologyMcpTools(LocalCosmosStore())
        handler = getattr(tools, spec.name)

        sig_params = set(inspect.signature(handler).parameters.keys())
        spec_params = set(spec.parameters.get("properties", {}).keys())

        assert spec_params == sig_params

    def test_handles_zero_tool_single_turn_answer_with_schema_in_system_prompt(
        self,
    ) -> None:
        store = LocalCosmosStore()
        store.load_dataset(make_mini_dataset(), BASE_TIME)
        tools = OntologyMcpTools(store)
        llm = ScriptedLLMClient(
            [lambda _m: LLMResponse(text="Governed analytics unsupported.")],
            model="gemini-2.5-flash",
        )
        agent = SupportAgent(llm, tools)

        result = agent.run("Compute 30-day MTTR by criticality")

        assert result.answer == "Governed analytics unsupported."
        assert result.turns == 1
        assert result.tool_traces == ()
        assert result.total_ru == 0.0
        assert ONTOLOGY_SCHEMA_URI in llm.received_messages[0][0].content

    def test_executes_multi_turn_triage_and_mitigation_workflow(self) -> None:
        store = LocalCosmosStore()
        store.load_dataset(make_mini_dataset(), BASE_TIME)
        tools = OntologyMcpTools(store)

        def turn_1(_msgs: Sequence[AgentMessage]) -> LLMResponse:
            return LLMResponse(
                tool_calls=(
                    ToolCall(
                        "get_incident_context",
                        {"incident_id": "inc-breach"},
                        "call-1",
                    ),
                    ToolCall(
                        "find_runbooks",
                        {"service_id": "svc-core", "symptom_query": "503"},
                        "call-2",
                    ),
                ),
                model="gemini-2.5-flash",
            )

        def turn_2(msgs: Sequence[AgentMessage]) -> LLMResponse:
            ctx_payload = json.loads(msgs[-2].content)
            return LLMResponse(
                tool_calls=(
                    ToolCall(
                        "log_agent_action",
                        {
                            "incident_id": "inc-breach",
                            "action_type": "MITIGATE",
                            "summary": "Executed rb-core",
                            "outcome": "SUCCESS",
                        },
                        "call-3",
                    ),
                    ToolCall(
                        "update_incident_status",
                        {
                            "incident_id": "inc-breach",
                            "new_status": "MITIGATED",
                            "etag": ctx_payload["etag"],
                        },
                        "call-4",
                    ),
                ),
                model="gemini-2.5-flash",
            )

        def turn_3(_msgs: Sequence[AgentMessage]) -> LLMResponse:
            return LLMResponse(
                text="Mitigated inc-breach using rb-core.",
                model="gemini-2.5-flash",
            )

        llm = ScriptedLLMClient([turn_1, turn_2, turn_3], model="gemini-2.5-flash")
        agent = SupportAgent(llm, tools)

        result = agent.run("Triage and mitigate inc-breach")

        assert result.answer == "Mitigated inc-breach using rb-core."
        assert result.turns == 3
        assert result.model == "gemini-2.5-flash"
        assert len(result.tool_traces) == 4
        assert result.total_ru > 0.0
        assert result.conflict_count == 0
        assert (
            store.get_incident_context("inc-breach").incident.status
            is IncidentStatus.MITIGATED
        )

    def test_recovers_from_http_412_conflict_by_rereading_etag(self) -> None:
        store = LocalCosmosStore()
        store.load_dataset(make_mini_dataset(), BASE_TIME)
        tools = OntologyMcpTools(store)

        def turn_1(_msgs: Sequence[AgentMessage]) -> LLMResponse:
            return LLMResponse(
                tool_calls=(
                    ToolCall(
                        "get_incident_context",
                        {"incident_id": "inc-breach"},
                        "c1",
                    ),
                )
            )

        def turn_2(msgs: Sequence[AgentMessage]) -> LLMResponse:
            stale_etag = json.loads(msgs[-1].content)["etag"]
            store.update_incident_status(
                "inc-breach", IncidentStatus.INVESTIGATING, stale_etag
            )
            return LLMResponse(
                tool_calls=(
                    ToolCall(
                        "update_incident_status",
                        {
                            "incident_id": "inc-breach",
                            "new_status": "MITIGATED",
                            "etag": stale_etag,
                        },
                        "c2",
                    ),
                )
            )

        def turn_3(msgs: Sequence[AgentMessage]) -> LLMResponse:
            conflict = json.loads(msgs[-1].content)
            assert conflict["http_status"] == 412
            return LLMResponse(
                tool_calls=(
                    ToolCall(
                        "get_incident_context",
                        {"incident_id": "inc-breach"},
                        "c3",
                    ),
                )
            )

        def turn_4(msgs: Sequence[AgentMessage]) -> LLMResponse:
            fresh_etag = json.loads(msgs[-1].content)["etag"]
            return LLMResponse(
                tool_calls=(
                    ToolCall(
                        "update_incident_status",
                        {
                            "incident_id": "inc-breach",
                            "new_status": "MITIGATED",
                            "etag": fresh_etag,
                        },
                        "c4",
                    ),
                )
            )

        def turn_5(_msgs: Sequence[AgentMessage]) -> LLMResponse:
            return LLMResponse(text="Recovered from 412 and mitigated inc-breach.")

        llm = ScriptedLLMClient([turn_1, turn_2, turn_3, turn_4, turn_5])
        agent = SupportAgent(llm, tools)

        result = agent.run("Update inc-breach to MITIGATED")

        assert result.conflict_count == 1
        assert result.turns == 5
        assert (
            store.get_incident_context("inc-breach").incident.status
            is IncidentStatus.MITIGATED
        )

    def test_recovers_gracefully_from_unknown_tool_call(self) -> None:
        store = LocalCosmosStore()
        store.load_dataset(make_mini_dataset(), BASE_TIME)
        tools = OntologyMcpTools(store)
        llm = ScriptedLLMClient(
            [
                lambda _m: LLMResponse(
                    tool_calls=(ToolCall("nonexistent_tool", {}, "bad-1"),)
                ),
                lambda msgs: LLMResponse(
                    text=f"Tool failed with {json.loads(msgs[-1].content)['error']}"
                ),
            ]
        )
        agent = SupportAgent(llm, tools)

        result = agent.run("Try unknown tool")

        assert result.answer == "Tool failed with UNKNOWN_TOOL"
        assert result.tool_traces[0].status == "invalid_input"

    def test_handles_null_metric_values_without_crashing(self) -> None:
        store = LocalCosmosStore()
        store.load_dataset(make_mini_dataset(), BASE_TIME)
        tools = _NullMetricsTools(store)
        llm = ScriptedLLMClient(
            [
                lambda _m: LLMResponse(
                    tool_calls=(ToolCall("list_active_incidents", {}, "n-1"),)
                ),
                lambda _m: LLMResponse(text="Handled null metrics."),
            ]
        )
        agent = SupportAgent(llm, tools)

        result = agent.run("List active incidents")

        assert result.total_ru == 0.0
        assert result.store_latency_ms == 0.0

    def test_runs_end_to_end_via_fallback_when_primary_provider_fails(self) -> None:
        store = LocalCosmosStore()
        store.load_dataset(make_mini_dataset(), BASE_TIME)
        tools = OntologyMcpTools(store)
        primary = FailingLLMClient(
            LLMProviderError("429 quota"), model="gemini-2.5-flash"
        )
        fallback = ScriptedLLMClient(
            [
                lambda _m: LLMResponse(
                    tool_calls=(ToolCall("list_active_incidents", {}, "fb-1"),),
                    model="gemma4:e4b",
                ),
                lambda _m: LLMResponse(
                    text="2 active incidents found via Ollama fallback.",
                    model="gemma4:e4b",
                ),
            ],
            model="gemma4:e4b",
        )
        agent = SupportAgent(FallbackLLMClient(primary, fallback), tools)

        result = agent.run("List active incidents")

        assert result.model == "gemma4:e4b"
        assert result.turns == 2
        assert len(result.tool_traces) == 1
        assert "Ollama fallback" in result.answer

    def test_does_not_execute_mutations_on_final_turn_when_max_turns_exceeded(
        self,
    ) -> None:
        store = LocalCosmosStore()
        store.load_dataset(make_mini_dataset(), BASE_TIME)
        tools = OntologyMcpTools(store)
        etag = store.get_incident_context("inc-breach").etag
        looping_llm = ScriptedLLMClient(
            [
                lambda _m: LLMResponse(
                    tool_calls=(
                        ToolCall(
                            "update_incident_status",
                            {
                                "incident_id": "inc-breach",
                                "new_status": "MITIGATED",
                                "etag": etag,
                            },
                        ),
                    )
                )
            ]
        )
        agent = SupportAgent(looping_llm, tools, max_turns=1)

        with pytest.raises(RuntimeError, match="max_turns"):
            agent.run("Mutate on final turn")

        assert (
            store.get_incident_context("inc-breach").incident.status
            is IncidentStatus.OPEN
        )

    @pytest.mark.parametrize("bad_turns", [0, -1, True])
    def test_rejects_invalid_max_turns(self, bad_turns: Any) -> None:
        store = LocalCosmosStore()
        tools = OntologyMcpTools(store)
        llm = ScriptedLLMClient([])

        with pytest.raises(ValueError, match="max_turns"):
            SupportAgent(llm, tools, max_turns=bad_turns)

    @pytest.mark.parametrize("bad_prompt", ["", "   "])
    def test_rejects_blank_prompt(self, bad_prompt: str) -> None:
        store = LocalCosmosStore()
        tools = OntologyMcpTools(store)
        agent = SupportAgent(ScriptedLLMClient([]), tools)

        with pytest.raises(ValueError, match="prompt"):
            agent.run(bad_prompt)
