"""Unit tests for GeminiLLMClient wire formatting and error handling."""

from __future__ import annotations

import sys
import types
from typing import Any

import pytest

from agent_memory.operational.agent import (
    DEFAULT_GEMINI_MODEL,
    MCP_TOOL_SPECS,
    AgentMessage,
    GeminiLLMClient,
    LLMProviderError,
    ToolCall,
)


class _FakeGeminiAPIError(Exception):
    """Simulates google.genai.errors.APIError (inherits Exception, not RuntimeError)."""


class TestGeminiLLMClient:
    def test_bundles_parallel_tool_responses_omits_empty_params_and_parses_calls(
        self,
    ) -> None:
        recorded: dict[str, Any] = {}

        class _FakeModels:
            def generate_content(
                self, *, model: str, contents: Any, config: Any
            ) -> Any:
                recorded["model"] = model
                recorded["contents"] = contents
                recorded["config"] = config
                return types.SimpleNamespace(
                    candidates=[
                        types.SimpleNamespace(
                            content=types.SimpleNamespace(parts=[])
                        )
                    ],
                    function_calls=[
                        types.SimpleNamespace(
                            name="get_incident_context",
                            args={"incident_id": "inc-breach"},
                            id="gem-1",
                        )
                    ],
                )

        fake_client = types.SimpleNamespace(models=_FakeModels())
        llm = GeminiLLMClient("test-key", client=fake_client)
        messages = [
            AgentMessage(role="system", content="System rules"),
            AgentMessage(role="user", content="Check inc-breach"),
            AgentMessage(role="assistant", content="", tool_calls=()),
            AgentMessage(
                role="assistant",
                tool_calls=(
                    ToolCall("list_active_incidents", {}, call_id="c-1"),
                    ToolCall(
                        "find_runbooks", {"service_id": "svc-core"}, call_id="c-2"
                    ),
                ),
            ),
            AgentMessage(
                role="tool",
                content='{"status": "ok"}',
                tool_name="list_active_incidents",
                tool_call_id="c-1",
            ),
            AgentMessage(
                role="tool",
                content="plain-text-output",
                tool_name="find_runbooks",
                tool_call_id="c-2",
            ),
        ]
        response = llm.complete(messages, MCP_TOOL_SPECS[:2])

        decls = recorded["config"]["tools"][0]["function_declarations"]
        assert llm.model_name == DEFAULT_GEMINI_MODEL
        assert recorded["model"] == DEFAULT_GEMINI_MODEL
        assert recorded["config"]["system_instruction"] == "System rules"
        assert "parameters_json_schema" in decls[0]
        assert "parameters" not in decls[0]
        assert "parameters_json_schema" not in decls[1]
        assert "parameters" not in decls[1]
        # Empty assistant message skipped; parallel tool responses bundled into 1 turn.
        assert len(recorded["contents"]) == 3
        tool_turn = recorded["contents"][2]
        assert tool_turn["role"] == "user"
        assert len(tool_turn["parts"]) == 2
        assert tool_turn["parts"][0]["function_response"]["id"] == "c-1"
        assert tool_turn["parts"][1]["function_response"]["response"] == {
            "output": "plain-text-output"
        }
        assert response.tool_calls == (
            ToolCall("get_incident_context", {"incident_id": "inc-breach"}, "gem-1"),
        )

    def test_omits_tools_when_empty_and_filters_gemini_thought_parts(
        self,
    ) -> None:
        recorded: dict[str, Any] = {}

        class _FakeModels:
            def generate_content(
                self, *, model: str, contents: Any, config: Any
            ) -> Any:
                _ = (model, contents)
                recorded["config"] = config
                return types.SimpleNamespace(
                    candidates=[
                        types.SimpleNamespace(
                            content=types.SimpleNamespace(
                                parts=[
                                    types.SimpleNamespace(
                                        text="Internal chain of thought.",
                                        thought=True,
                                    ),
                                    types.SimpleNamespace(
                                        text="All clear.", thought=False
                                    ),
                                ]
                            )
                        )
                    ],
                    function_calls=[],
                )

        llm = GeminiLLMClient("k", client=types.SimpleNamespace(models=_FakeModels()))
        res = llm.complete([AgentMessage(role="user", content="Hi")], ())

        assert "tools" not in recorded["config"]
        assert res.text == "All clear."

    def test_wraps_sdk_api_errors_as_provider_error(self) -> None:
        class _QuotaModels:
            def generate_content(self, **_kwargs: Any) -> Any:
                raise _FakeGeminiAPIError("429 RESOURCE_EXHAUSTED")

        llm = GeminiLLMClient("k", client=types.SimpleNamespace(models=_QuotaModels()))

        with pytest.raises(LLMProviderError, match="429"):
            llm.complete([AgentMessage(role="user", content="Hi")], ())

    def test_raises_provider_error_on_empty_response(self) -> None:
        class _EmptyModels:
            def generate_content(self, **_kwargs: Any) -> Any:
                return types.SimpleNamespace(text="", function_calls=[])

        llm = GeminiLLMClient("k", client=types.SimpleNamespace(models=_EmptyModels()))

        with pytest.raises(LLMProviderError, match="empty"):
            llm.complete([AgentMessage(role="user", content="Hi")], ())

    def test_preserves_and_echoes_thought_signature_on_tool_calls(self) -> None:
        recorded: dict[str, Any] = {}
        sig_in = b"sig-turn-1"
        sig_out = b"sig-turn-2"

        class _ThinkingModels:
            def generate_content(
                self, *, model: str, contents: Any, config: Any
            ) -> Any:
                _ = (model, config)
                recorded["contents"] = contents
                return types.SimpleNamespace(
                    candidates=[
                        types.SimpleNamespace(
                            content=types.SimpleNamespace(
                                parts=[
                                    types.SimpleNamespace(
                                        function_call=types.SimpleNamespace(
                                            name="find_runbooks",
                                            args={
                                                "service_id": "svc-core",
                                                "symptom_query": "503",
                                            },
                                            id="gem-2",
                                        ),
                                        thought_signature=sig_out,
                                    )
                                ]
                            )
                        )
                    ],
                    function_calls=[],
                )

        llm = GeminiLLMClient(
            "k", client=types.SimpleNamespace(models=_ThinkingModels())
        )
        messages = [
            AgentMessage(role="user", content="Investigate inc-breach"),
            AgentMessage(
                role="assistant",
                tool_calls=(
                    ToolCall(
                        "get_incident_context",
                        {"incident_id": "inc-breach"},
                        call_id="gem-1",
                        thought_signature=sig_in,
                    ),
                ),
            ),
            AgentMessage(
                role="tool",
                content='{"status": "ok"}',
                tool_name="get_incident_context",
                tool_call_id="gem-1",
            ),
        ]

        res = llm.complete(messages, MCP_TOOL_SPECS[:2])

        model_part = recorded["contents"][1]["parts"][0]
        assert model_part["thought_signature"] == sig_in
        assert res.tool_calls == (
            ToolCall(
                "find_runbooks",
                {"service_id": "svc-core", "symptom_query": "503"},
                call_id="gem-2",
                thought_signature=sig_out,
            ),
        )

    def test_handles_parallel_tool_calls_mixed_parts_and_omits_empty_signature(
        self,
    ) -> None:
        recorded: dict[str, Any] = {}
        sig_first = b"sig-parallel-1"

        class _MixedModels:
            def generate_content(
                self, *, model: str, contents: Any, config: Any
            ) -> Any:
                _ = (model, config)
                recorded["contents"] = contents
                return types.SimpleNamespace(
                    candidates=[
                        types.SimpleNamespace(
                            content=types.SimpleNamespace(
                                parts=[
                                    types.SimpleNamespace(
                                        text="Hidden thinking", thought=True
                                    ),
                                    types.SimpleNamespace(
                                        text="Checking both tools.", thought=False
                                    ),
                                    types.SimpleNamespace(
                                        function_call=types.SimpleNamespace(
                                            name="list_active_incidents",
                                            args={},
                                            id="c-1",
                                        ),
                                        thought_signature=sig_first,
                                    ),
                                    types.SimpleNamespace(
                                        function_call=types.SimpleNamespace(
                                            name="find_runbooks",
                                            args={
                                                "service_id": "svc-core",
                                                "symptom_query": "503",
                                            },
                                            id="c-2",
                                        ),
                                        thought_signature=b"",
                                    ),
                                ]
                            )
                        )
                    ],
                    function_calls=[],
                )

        llm = GeminiLLMClient(
            "k", client=types.SimpleNamespace(models=_MixedModels())
        )
        messages = [
            AgentMessage(role="user", content="Run checks"),
            AgentMessage(
                role="assistant",
                tool_calls=(
                    ToolCall("list_active_incidents", {}, thought_signature=b""),
                ),
            ),
        ]

        res = llm.complete(messages, MCP_TOOL_SPECS[:2])

        assert "thought_signature" not in recorded["contents"][1]["parts"][0]
        assert res.text == "Checking both tools."
        assert res.tool_calls == (
            ToolCall(
                "list_active_incidents",
                {},
                call_id="c-1",
                thought_signature=sig_first,
            ),
            ToolCall(
                "find_runbooks",
                {"service_id": "svc-core", "symptom_query": "503"},
                call_id="c-2",
                thought_signature=None,
            ),
        )

    def test_wraps_pydantic_style_validation_error_as_provider_error(self) -> None:
        class ValidationError(ValueError):
            """Simulates pydantic.ValidationError inheriting ValueError."""

        class _ValidationErrModels:
            def generate_content(self, **_kwargs: Any) -> Any:
                raise ValidationError("schema rejected by SDK")

        llm = GeminiLLMClient(
            "k", client=types.SimpleNamespace(models=_ValidationErrModels())
        )

        with pytest.raises(LLMProviderError, match="schema rejected"):
            llm.complete([AgentMessage(role="user", content="Hi")], ())

    def test_propagates_programming_errors_without_wrapping(self) -> None:
        class _TypeErrModels:
            def generate_content(self, **_kwargs: Any) -> Any:
                raise TypeError("bad config type")

        llm = GeminiLLMClient(
            "k", client=types.SimpleNamespace(models=_TypeErrModels())
        )

        with pytest.raises(TypeError, match="bad config type"):
            llm.complete([AgentMessage(role="user", content="Hi")], ())

    @pytest.mark.parametrize(
        "bad_call",
        [
            types.SimpleNamespace(name="", args={}),
            types.SimpleNamespace(name="get_incident_context", args="{bad-json"),
            types.SimpleNamespace(name="get_incident_context", args=123),
        ],
    )
    def test_raises_provider_error_on_malformed_function_call(
        self, bad_call: Any
    ) -> None:
        class _BadCallModels:
            def generate_content(self, **_kwargs: Any) -> Any:
                return types.SimpleNamespace(text="", function_calls=[bad_call])

        llm = GeminiLLMClient(
            "k", client=types.SimpleNamespace(models=_BadCallModels())
        )

        with pytest.raises(LLMProviderError):
            llm.complete([AgentMessage(role="user", content="Hi")], ())

    @pytest.mark.parametrize(("api_key", "model"), [("", "m"), ("k", "   ")])
    def test_rejects_blank_api_key_or_model(self, api_key: str, model: str) -> None:
        with pytest.raises(ValueError, match="non-empty"):
            GeminiLLMClient(api_key, model=model, client=object())

    def test_raises_clear_runtime_error_when_google_genai_missing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setitem(sys.modules, "google", None)
        monkeypatch.setitem(sys.modules, "google.genai", None)

        with pytest.raises(RuntimeError, match="google-genai"):
            GeminiLLMClient("test-key")
