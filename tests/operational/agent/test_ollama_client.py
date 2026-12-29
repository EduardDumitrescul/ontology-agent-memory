"""Unit tests for OllamaLLMClient wire formatting and urllib transport."""

from __future__ import annotations

import http.client
import json
import urllib.request
from typing import Any

import pytest

from agent_memory.operational.agent import (
    DEFAULT_OLLAMA_MODEL,
    MCP_TOOL_SPECS,
    AgentMessage,
    LLMProviderError,
    OllamaLLMClient,
    ToolCall,
)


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
            ["not-a-mapping"],
            "raw-string",
            None,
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
    def test_raises_provider_error_on_malformed_or_non_mapping_response(
        self, bad_payload: Any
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
        "exc",
        [
            OSError("connection refused"),
            http.client.RemoteDisconnected("closed"),
        ],
    )
    def test_default_urllib_transport_wraps_network_errors(
        self, monkeypatch: pytest.MonkeyPatch, exc: Exception
    ) -> None:
        def _failing_urlopen(_req: Any, *, timeout: float) -> Any:
            _ = timeout
            raise exc

        monkeypatch.setattr(urllib.request, "urlopen", _failing_urlopen)
        llm = OllamaLLMClient()

        with pytest.raises(LLMProviderError):
            llm.complete([AgentMessage(role="user", content="Hi")], ())

    @pytest.mark.parametrize(
        "raw_body",
        [b"\xff\xfe", b"not-valid-json", b'["not-an-object"]'],
    )
    def test_default_urllib_transport_wraps_invalid_response_bytes(
        self, monkeypatch: pytest.MonkeyPatch, raw_body: bytes
    ) -> None:
        class _FakeResp:
            def __enter__(self) -> _FakeResp:
                return self

            def __exit__(self, *_: object) -> None:
                return None

            def read(self) -> bytes:
                return raw_body

        monkeypatch.setattr(
            urllib.request, "urlopen", lambda _req, *, timeout: _FakeResp()
        )
        llm = OllamaLLMClient()

        with pytest.raises(LLMProviderError):
            llm.complete([AgentMessage(role="user", content="Hi")], ())
