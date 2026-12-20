"""Unit and integration tests for SupportAgent, Gemini, Ollama, and Fallback."""

from __future__ import annotations

import http.client
import inspect
import json
import sys
import types
import urllib.request
from collections.abc import Callable, Sequence
from typing import Any

import pytest
from helpers import BASE_TIME, make_mini_dataset

from agent_memory.data.models import IncidentStatus
from agent_memory.operational.agent import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_OLLAMA_MODEL,
    MCP_TOOL_SPECS,
    AgentMessage,
    AgentRunResult,
    FallbackLLMClient,
    GeminiLLMClient,
    LLMProviderError,
    LLMResponse,
    OllamaLLMClient,
    SupportAgent,
    ToolCall,
    ToolSpec,
    ToolTrace,
)
from agent_memory.operational.mcp import ONTOLOGY_SCHEMA_URI, OntologyMcpTools
from agent_memory.operational.store import LocalCosmosStore


class _ScriptedLLMClient:
    """Deterministic LLMClient fake executing a scripted turn sequence."""

    def __init__(
        self,
        steps: Sequence[Callable[[Sequence[AgentMessage]], LLMResponse]],
        *,
        model: str = "fake-llm",
    ) -> None:
        self._steps = list(steps)
        self._index = 0
        self._model = model
        self.received_messages: list[list[AgentMessage]] = []

    @property
    def model_name(self) -> str:
        return self._model

    def complete(
        self,
        messages: Sequence[AgentMessage],
        tools: Sequence[ToolSpec],
    ) -> LLMResponse:
        _ = tools
        self.received_messages.append(list(messages))
        step = self._steps[self._index]
        self._index += 1
        return step(messages)


class _FailingLLMClient:
    """Fake LLMClient raising a configured exception on complete()."""

    def __init__(self, exc: Exception, *, model: str = "failing-primary") -> None:
        self._exc = exc
        self._model = model

    @property
    def model_name(self) -> str:
        return self._model

    def complete(
        self,
        messages: Sequence[AgentMessage],
        tools: Sequence[ToolSpec],
    ) -> LLMResponse:
        _ = (messages, tools)
        raise self._exc


class _FakeGeminiAPIError(Exception):
    """Simulates google.genai.errors.APIError (inherits Exception, not RuntimeError)."""


class TestAgentDTOValidation:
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

    def test_tool_trace_rejects_invalid_fields(self) -> None:
        with pytest.raises(ValueError, match="name"):
            ToolTrace("", {}, {}, 1.0, 1.0, "ok")
        with pytest.raises(ValueError, match="ru_charge"):
            ToolTrace("t", {}, {}, 1.0, -0.5, "ok")
        with pytest.raises(ValueError, match="duration_ms"):
            ToolTrace("t", {}, {}, True, 1.0, "ok")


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
        # 0-arg `list_active_incidents` must omit `parameters` for Gemini API.
        assert "parameters" in decls[0]
        assert "parameters" not in decls[1]
        # Parallel tool responses must coalesce into ONE `user` content turn.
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

    def test_wraps_sdk_api_errors_and_empty_responses_as_provider_error(self) -> None:
        class _QuotaModels:
            def generate_content(self, **_kwargs: Any) -> Any:
                raise _FakeGeminiAPIError("429 RESOURCE_EXHAUSTED")

        class _EmptyModels:
            def generate_content(self, **_kwargs: Any) -> Any:
                return types.SimpleNamespace(text="", function_calls=[])

        quota_llm = GeminiLLMClient(
            "k", client=types.SimpleNamespace(models=_QuotaModels())
        )
        empty_llm = GeminiLLMClient(
            "k", client=types.SimpleNamespace(models=_EmptyModels())
        )

        with pytest.raises(LLMProviderError, match="429"):
            quota_llm.complete([AgentMessage(role="user", content="Hi")], ())

        with pytest.raises(LLMProviderError, match="empty"):
            empty_llm.complete([AgentMessage(role="user", content="Hi")], ())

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


class TestOllamaLLMClient:
    def test_formats_all_message_roles_and_parses_tool_calls(self) -> None:
        captured: dict[str, Any] = {}

        def _fake_post(
            url: str, payload: dict[str, Any], timeout_s: float
        ) -> dict[str, Any]:
            captured["url"] = url
            captured["payload"] = payload
            captured["timeout_s"] = timeout_s
            return {
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "ol-1",
                            "function": {
                                "name": "find_runbooks",
                                "arguments": json.dumps(
                                    {
                                        "service_id": "svc-core",
                                        "symptom_query": "503",
                                    }
                                ),
                            },
                        },
                        {
                            "id": None,
                            "function": {
                                "name": "list_active_incidents",
                                "arguments": {},
                            },
                        },
                    ],
                }
            }

        llm = OllamaLLMClient(
            base_url="http://localhost:11434/",
            timeout_s=30.0,
            post_json=_fake_post,
        )
        messages = [
            AgentMessage(role="system", content="System rules"),
            AgentMessage(role="user", content="Find runbooks"),
            AgentMessage(
                role="assistant",
                tool_calls=(ToolCall("list_active_incidents", {}, "c-0"),),
            ),
            AgentMessage(
                role="tool",
                content='{"status": "ok"}',
                tool_name="list_active_incidents",
            ),
        ]
        response = llm.complete(messages, MCP_TOOL_SPECS[:1])

        assert llm.model_name == DEFAULT_OLLAMA_MODEL
        assert captured["url"] == "http://localhost:11434/api/chat"
        assert captured["payload"]["stream"] is False
        assert captured["timeout_s"] == 30.0
        assert [m["role"] for m in captured["payload"]["messages"]] == [
            "system",
            "user",
            "assistant",
            "tool",
        ]
        assert captured["payload"]["messages"][2]["tool_calls"][0]["function"][
            "name"
        ] == "list_active_incidents"
        assert captured["payload"]["messages"][3]["tool_name"] == (
            "list_active_incidents"
        )
        assert response.tool_calls == (
            ToolCall(
                "find_runbooks",
                {"service_id": "svc-core", "symptom_query": "503"},
                "ol-1",
            ),
            ToolCall("list_active_incidents", {}, "ollama-call-2"),
        )

    def test_omits_tools_when_empty(self) -> None:
        captured: dict[str, Any] = {}

        def _fake_post(
            _u: str, payload: dict[str, Any], _t: float
        ) -> dict[str, Any]:
            captured["payload"] = payload
            return {"message": {"role": "assistant", "content": "Hello"}}

        llm = OllamaLLMClient(post_json=_fake_post)
        res = llm.complete([AgentMessage(role="user", content="Hi")], ())

        assert "tools" not in captured["payload"]
        assert res.text == "Hello"

    @pytest.mark.parametrize(
        ("base_url", "model", "timeout_s"),
        [
            ("", "m", 10.0),
            ("file:///etc/passwd", "m", 10.0),
            ("ftp://localhost:11434", "m", 10.0),
            ("http://", "m", 10.0),
            ("http://localhost:11434", " ", 10.0),
            ("http://localhost:11434", "m", 0.0),
            ("http://localhost:11434", "m", True),
        ],
    )
    def test_rejects_invalid_config(
        self, base_url: str, model: str, timeout_s: Any
    ) -> None:
        with pytest.raises(ValueError):
            OllamaLLMClient(
                base_url=base_url, model=model, timeout_s=timeout_s
            )

    @pytest.mark.parametrize(
        "bad_payload",
        [
            {"unexpected": True},
            {"message": {"content": "", "tool_calls": "not-a-list"}},
            {"message": {"content": "", "tool_calls": [{"function": {"name": " "}}]}},
            {
                "message": {
                    "content": "",
                    "tool_calls": [
                        {"function": {"name": "t", "arguments": "{bad-json"}}
                    ],
                }
            },
            {"message": {"content": "   ", "tool_calls": []}},
        ],
    )
    def test_raises_provider_error_on_malformed_response(
        self, bad_payload: dict[str, Any]
    ) -> None:
        llm = OllamaLLMClient(post_json=lambda _u, _p, _t: bad_payload)

        with pytest.raises(LLMProviderError):
            llm.complete([AgentMessage(role="user", content="Hi")], ())

    def test_default_urllib_transport_posts_json_and_parses_response(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured: dict[str, Any] = {}

        class _FakeResp:
            def __enter__(self) -> _FakeResp:
                return self

            def __exit__(self, *_: object) -> None:
                return None

            def read(self) -> bytes:
                return json.dumps(
                    {"message": {"role": "assistant", "content": "From urllib"}}
                ).encode("utf-8")

        def _fake_urlopen(req: Any, *, timeout: float) -> _FakeResp:
            captured["url"] = req.full_url
            captured["method"] = req.get_method()
            captured["timeout"] = timeout
            captured["body"] = json.loads(req.data.decode("utf-8"))
            return _FakeResp()

        monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
        llm = OllamaLLMClient(timeout_s=15.0)

        res = llm.complete([AgentMessage(role="user", content="Hi")], ())

        assert captured["url"] == "http://localhost:11434/api/chat"
        assert captured["method"] == "POST"
        assert captured["timeout"] == 15.0
        assert captured["body"]["stream"] is False
        assert res.text == "From urllib"

    @pytest.mark.parametrize(
        "outcome",
        [
            OSError("connection refused"),
            http.client.RemoteDisconnected("closed"),
            b"not-valid-json",
            b'["not-an-object"]',
        ],
    )
    def test_default_urllib_transport_wraps_network_and_json_errors(
        self, monkeypatch: pytest.MonkeyPatch, outcome: Any
    ) -> None:
        class _FakeResp:
            def __enter__(self) -> _FakeResp:
                return self

            def __exit__(self, *_: object) -> None:
                return None

            def read(self) -> bytes:
                return outcome

        def _fake_urlopen(_req: Any, *, timeout: float) -> _FakeResp:
            _ = timeout
            if isinstance(outcome, Exception):
                raise outcome
            return _FakeResp()

        monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
        llm = OllamaLLMClient()

        with pytest.raises(LLMProviderError):
            llm.complete([AgentMessage(role="user", content="Hi")], ())


class TestFallbackLLMClient:
    def test_recovers_back_to_primary_after_transient_fallback(self) -> None:
        def _fail_once(_m: Sequence[AgentMessage]) -> LLMResponse:
            raise LLMProviderError("429 quota exceeded")

        def _succeed(_m: Sequence[AgentMessage]) -> LLMResponse:
            return LLMResponse(text="from gemini", model="gemini-2.5-flash")

        primary = _ScriptedLLMClient(
            [_fail_once, _succeed], model="gemini-2.5-flash"
        )
        fallback = _ScriptedLLMClient(
            [lambda _m: LLMResponse(text="from ollama", model="gemma4:e4b")],
            model="gemma4:e4b",
        )
        client = FallbackLLMClient(primary, fallback)

        turn_1 = client.complete([AgentMessage(role="user", content="1")], ())
        assert turn_1.text == "from ollama"
        assert client.used_fallback is True
        assert client.model_name == "gemma4:e4b"

        turn_2 = client.complete([AgentMessage(role="user", content="2")], ())
        assert turn_2.text == "from gemini"
        assert client.used_fallback is False
        assert client.model_name == "gemini-2.5-flash"

    def test_does_not_mark_used_fallback_when_both_providers_fail(self) -> None:
        client = FallbackLLMClient(
            _FailingLLMClient(LLMProviderError("gemini down"), model="gemini"),
            _FailingLLMClient(OSError("ollama down"), model="ollama"),
        )

        with pytest.raises(OSError, match="ollama down"):
            client.complete([AgentMessage(role="user", content="Hi")], ())

        assert client.used_fallback is False
        assert client.model_name == "gemini"

    def test_propagates_non_transient_value_error_without_fallback(self) -> None:
        fallback = _ScriptedLLMClient(
            [lambda _m: LLMResponse(text="should not run")], model="gemma4:e4b"
        )
        client = FallbackLLMClient(
            _FailingLLMClient(ValueError("programming bug")), fallback
        )

        with pytest.raises(ValueError, match="programming bug"):
            client.complete([AgentMessage(role="user", content="Hi")], ())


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
        llm = _ScriptedLLMClient(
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

        llm = _ScriptedLLMClient([turn_1, turn_2, turn_3], model="gemini-2.5-flash")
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

        llm = _ScriptedLLMClient([turn_1, turn_2, turn_3, turn_4, turn_5])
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
        llm = _ScriptedLLMClient(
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

    def test_runs_end_to_end_via_fallback_when_primary_provider_fails(self) -> None:
        store = LocalCosmosStore()
        store.load_dataset(make_mini_dataset(), BASE_TIME)
        tools = OntologyMcpTools(store)
        primary = _FailingLLMClient(
            LLMProviderError("429 quota"), model="gemini-2.5-flash"
        )
        fallback = _ScriptedLLMClient(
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
        looping_llm = _ScriptedLLMClient(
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
        llm = _ScriptedLLMClient([])

        with pytest.raises(ValueError, match="max_turns"):
            SupportAgent(llm, tools, max_turns=bad_turns)

    @pytest.mark.parametrize("bad_prompt", ["", "   "])
    def test_rejects_blank_prompt(self, bad_prompt: str) -> None:
        store = LocalCosmosStore()
        tools = OntologyMcpTools(store)
        agent = SupportAgent(_ScriptedLLMClient([]), tools)

        with pytest.raises(ValueError, match="prompt"):
            agent.run(bad_prompt)
