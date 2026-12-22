"""Unit tests for operational agent DTO validation."""

from __future__ import annotations

from typing import Any

import pytest

from agent_memory.operational.agent import (
    AgentRunResult,
    LLMProviderError,
    LLMResponse,
    ToolCall,
    ToolSpec,
    ToolTrace,
)
from agent_memory.operational.agent.protocols import coerce_tool_arguments


class TestAgentDTOValidation:
    @pytest.mark.parametrize(
        ("name", "description", "match"),
        [("", "Desc", "name"), ("tool", "   ", "description")],
    )
    def test_tool_spec_rejects_blank_fields(
        self, name: str, description: str, match: str
    ) -> None:
        with pytest.raises(ValueError, match=match):
            ToolSpec(name=name, description=description, parameters={})

    @pytest.mark.parametrize("bad_name", ["", "   "])
    def test_tool_call_rejects_blank_name(self, bad_name: str) -> None:
        with pytest.raises(ValueError, match="name"):
            ToolCall(name=bad_name, arguments={})

    @pytest.mark.parametrize("bad_sig", ["not-bytes", 123])
    def test_tool_call_rejects_non_bytes_thought_signature(
        self, bad_sig: Any
    ) -> None:
        with pytest.raises(ValueError, match="thought_signature"):
            ToolCall(name="find_runbooks", arguments={}, thought_signature=bad_sig)

    def test_llm_response_rejects_empty_text_and_no_tool_calls(self) -> None:
        with pytest.raises(ValueError, match="non-empty"):
            LLMResponse(text="   ", tool_calls=())

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"answer": " ", "turns": 1}, "answer"),
            (
                {"answer": "ok", "total_latency_ms": -1.0, "turns": 1},
                "total_latency_ms",
            ),
            (
                {"answer": "ok", "total_latency_ms": True, "turns": 1},
                "total_latency_ms",
            ),
            (
                {"answer": "ok", "store_latency_ms": float("nan"), "turns": 1},
                "store_latency_ms",
            ),
            ({"answer": "ok", "total_ru": float("inf"), "turns": 1}, "total_ru"),
            ({"answer": "ok", "turns": 0}, "turns"),
            ({"answer": "ok", "turns": True}, "turns"),
            ({"answer": "ok", "turns": 1, "conflict_count": -1}, "conflict_count"),
            ({"answer": "ok", "turns": 1, "conflict_count": True}, "conflict_count"),
        ],
    )
    def test_agent_run_result_rejects_invalid_fields(
        self, kwargs: dict[str, Any], match: str
    ) -> None:
        defaults: dict[str, Any] = {
            "answer": "Done",
            "tool_traces": (),
            "total_latency_ms": 1.0,
            "store_latency_ms": 0.5,
            "total_ru": 5.0,
            "turns": 1,
            "model": "test-model",
            "conflict_count": 0,
        }
        defaults.update(kwargs)
        with pytest.raises(ValueError, match=match):
            AgentRunResult(**defaults)

    @pytest.mark.parametrize(
        ("name", "duration_ms", "ru_charge", "status", "match"),
        [
            ("", 1.0, 1.0, "ok", "name"),
            ("t", 1.0, 1.0, " ", "status"),
            ("t", True, 1.0, "ok", "duration_ms"),
            ("t", 1.0, -0.5, "ok", "ru_charge"),
        ],
    )
    def test_tool_trace_rejects_invalid_fields(
        self,
        name: str,
        duration_ms: Any,
        ru_charge: Any,
        status: str,
        match: str,
    ) -> None:
        with pytest.raises(ValueError, match=match):
            ToolTrace(name, {}, {}, duration_ms, ru_charge, status)

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            (None, {}),
            ({"incident_id": "inc-1"}, {"incident_id": "inc-1"}),
            ('{"depth": 2}', {"depth": 2}),
        ],
    )
    def test_coerce_tool_arguments_normalizes_valid_inputs(
        self, raw: Any, expected: dict[str, Any]
    ) -> None:
        assert coerce_tool_arguments(raw) == expected

    @pytest.mark.parametrize("raw", ["[1, 2]", "{bad-json", 42])
    def test_coerce_tool_arguments_rejects_malformed_inputs(
        self, raw: Any
    ) -> None:
        with pytest.raises(LLMProviderError):
            coerce_tool_arguments(raw)
