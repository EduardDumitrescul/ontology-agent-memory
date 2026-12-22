"""Local Ollama `/api/chat` LLMClient adapter (`gemma4:e4b`)."""

from __future__ import annotations

import http.client
import json
import math
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from agent_memory.operational.agent.protocols import (
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OLLAMA_MODEL,
    AgentMessage,
    LLMProviderError,
    LLMResponse,
    ToolCall,
    ToolSpec,
    coerce_tool_arguments,
    require_non_empty,
)

DEFAULT_HTTP_TIMEOUT_S = 60.0
_ALLOWED_URL_SCHEMES = frozenset({"http", "https"})

JsonPoster = Callable[[str, dict[str, Any], float], dict[str, Any]]


class OllamaLLMClient:
    """`LLMClient` backed by a local Ollama `/api/chat` server (`gemma4:e4b`)."""

    def __init__(
        self,
        *,
        base_url: str = DEFAULT_OLLAMA_BASE_URL,
        model: str = DEFAULT_OLLAMA_MODEL,
        timeout_s: float = DEFAULT_HTTP_TIMEOUT_S,
        post_json: JsonPoster | None = None,
    ) -> None:
        _require_http_url(base_url, "base_url")
        require_non_empty(model, "model")
        if (
            isinstance(timeout_s, bool)
            or not math.isfinite(timeout_s)
            or timeout_s <= 0
        ):
            raise ValueError("timeout_s must be a positive finite number")
        self._endpoint = f"{base_url.rstrip('/')}/api/chat"
        self._model = model
        self._timeout_s = timeout_s
        self._post_json = post_json if post_json is not None else _urllib_post_json

    @property
    def model_name(self) -> str:
        return self._model

    def complete(
        self,
        messages: Sequence[AgentMessage],
        tools: Sequence[ToolSpec],
    ) -> LLMResponse:
        """Send an Ollama `/api/chat` tool-calling request and parse the turn."""
        payload: dict[str, Any] = {
            "model": self._model,
            "stream": False,
            "messages": [_format_ollama_message(msg) for msg in messages],
        }
        if tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": spec.name,
                        "description": spec.description,
                        "parameters": dict(spec.parameters),
                    },
                }
                for spec in tools
            ]

        data = self._post_json(self._endpoint, payload, self._timeout_s)
        if not isinstance(data, Mapping):
            raise LLMProviderError("Ollama response payload must be a JSON object")
        message = data.get("message")
        if not isinstance(message, Mapping):
            raise LLMProviderError("Ollama response missing 'message' object")

        raw_calls = message.get("tool_calls") or ()
        if isinstance(raw_calls, str | bytes) or not isinstance(raw_calls, Sequence):
            raise LLMProviderError("Ollama 'tool_calls' must be a list")

        parsed_calls: list[ToolCall] = []
        for idx, raw in enumerate(raw_calls):
            fn = raw.get("function") if isinstance(raw, Mapping) else None
            name = fn.get("name") if isinstance(fn, Mapping) else None
            if not isinstance(name, str) or not name.strip():
                raise LLMProviderError(f"Malformed Ollama tool_call at index {idx}")
            call_id = str(raw.get("id") or f"ollama-call-{idx + 1}")
            parsed_calls.append(
                ToolCall(
                    name=name.strip(),
                    arguments=coerce_tool_arguments(fn.get("arguments")),
                    call_id=call_id,
                )
            )
        text = str(message.get("content") or "").strip()
        if not text and not parsed_calls:
            raise LLMProviderError(
                f"Ollama returned empty response ({self._model})"
            )
        return LLMResponse(
            text=text, tool_calls=tuple(parsed_calls), model=self._model
        )


def _format_ollama_message(msg: AgentMessage) -> dict[str, Any]:
    if msg.role == "tool":
        return {
            "role": "tool",
            "content": msg.content,
            "tool_name": msg.tool_name or "unknown_tool",
        }
    payload: dict[str, Any] = {"role": msg.role, "content": msg.content}
    if msg.role == "assistant" and msg.tool_calls:
        payload["tool_calls"] = [
            {
                "id": call.call_id,
                "type": "function",
                "function": {
                    "name": call.name,
                    "arguments": dict(call.arguments),
                },
            }
            for call in msg.tool_calls
        ]
    return payload


def _urllib_post_json(
    url: str, payload: dict[str, Any], timeout_s: float
) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw_bytes = resp.read()
    except (http.client.HTTPException, OSError) as exc:
        raise LLMProviderError(f"Ollama request failed ({url}): {exc}") from exc
    try:
        parsed = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise LLMProviderError(f"Invalid JSON from Ollama ({url}): {exc}") from exc
    if not isinstance(parsed, dict):
        raise LLMProviderError("Ollama response payload must be a JSON object")
    return parsed


def _require_http_url(value: str, field_name: str) -> None:
    require_non_empty(value, field_name)
    parsed = urllib.parse.urlparse(value)
    if parsed.scheme not in _ALLOWED_URL_SCHEMES or not parsed.netloc:
        raise ValueError(
            f"{field_name} must be an http:// or https:// URL with a host"
        )
