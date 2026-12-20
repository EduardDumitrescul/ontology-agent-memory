"""Gemini (free-tier primary), Ollama (offline fallback), and Fallback clients."""

from __future__ import annotations

import http.client
import json
import math
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from agent_memory.operational.agent.protocols import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OLLAMA_MODEL,
    AgentMessage,
    LLMClient,
    LLMProviderError,
    LLMResponse,
    ToolCall,
    ToolSpec,
)

DEFAULT_HTTP_TIMEOUT_S = 60.0
_ALLOWED_URL_SCHEMES = frozenset({"http", "https"})

JsonPoster = Callable[[str, dict[str, Any], float], dict[str, Any]]


class GeminiLLMClient:
    """`LLMClient` backed by the Google GenAI SDK (`gemini-2.5-flash` free tier)."""

    def __init__(
        self,
        api_key: str,
        *,
        model: str = DEFAULT_GEMINI_MODEL,
        client: Any | None = None,
    ) -> None:
        _require_non_empty(api_key, "api_key")
        _require_non_empty(model, "model")
        self._model = model
        self._client = client if client is not None else _build_gemini_client(api_key)

    @property
    def model_name(self) -> str:
        return self._model

    def complete(
        self,
        messages: Sequence[AgentMessage],
        tools: Sequence[ToolSpec],
    ) -> LLMResponse:
        """Invoke `models.generate_content` with MCP tool declarations."""
        system_instruction, contents = _format_gemini_messages(messages)
        config: dict[str, Any] = {}
        if tools:
            config["tools"] = [
                {
                    "function_declarations": [
                        _format_gemini_declaration(spec) for spec in tools
                    ]
                }
            ]
        if system_instruction:
            config["system_instruction"] = system_instruction

        try:
            response = self._client.models.generate_content(
                model=self._model, contents=contents, config=config
            )
        except (ValueError, TypeError):
            raise
        except Exception as exc:
            raise LLMProviderError(
                f"Gemini request failed ({self._model}): {exc}"
            ) from exc

        raw_calls = getattr(response, "function_calls", None) or ()
        parsed_calls = tuple(_parse_gemini_call(call) for call in raw_calls)
        text = _extract_gemini_text(response, has_function_calls=bool(parsed_calls))
        if not text and not parsed_calls:
            raise LLMProviderError(
                f"Gemini returned empty response ({self._model})"
            )
        return LLMResponse(text=text, tool_calls=parsed_calls, model=self._model)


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
        _require_non_empty(model, "model")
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
                    arguments=_coerce_arguments(fn.get("arguments")),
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


class FallbackLLMClient:
    """Resilient `LLMClient` trying primary (Gemini) then fallback (Ollama).

    Intended for single-session use; tracks whether the most recent successful
    completion used the fallback provider.
    """

    def __init__(self, primary: LLMClient, fallback: LLMClient) -> None:
        self._primary = primary
        self._fallback = fallback
        self._used_fallback = False

    @property
    def model_name(self) -> str:
        return (
            self._fallback.model_name
            if self._used_fallback
            else self._primary.model_name
        )

    @property
    def used_fallback(self) -> bool:
        """Whether the most recent successful turn fell back to the secondary."""
        return self._used_fallback

    def complete(
        self,
        messages: Sequence[AgentMessage],
        tools: Sequence[ToolSpec],
    ) -> LLMResponse:
        """Invoke primary LLM; fall back on provider/I/O failures."""
        try:
            response = self._primary.complete(messages, tools)
        except (LLMProviderError, OSError):
            response = self._fallback.complete(messages, tools)
            self._used_fallback = True
            return response
        self._used_fallback = False
        return response


def _build_gemini_client(api_key: str) -> Any:
    try:
        from google import genai  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "google-genai is required for GeminiLLMClient; "
            "install it with `pip install google-genai`."
        ) from exc
    return genai.Client(api_key=api_key)


def _format_gemini_declaration(spec: ToolSpec) -> dict[str, Any]:
    decl: dict[str, Any] = {
        "name": spec.name,
        "description": spec.description,
    }
    # Gemini rejects OBJECT schemas with empty `properties`; omit for 0-arg tools.
    if spec.parameters.get("properties"):
        decl["parameters"] = dict(spec.parameters)
    return decl


def _format_gemini_messages(
    messages: Sequence[AgentMessage],
) -> tuple[str, list[dict[str, Any]]]:
    system_parts: list[str] = []
    contents: list[dict[str, Any]] = []
    for msg in messages:
        if msg.role == "system":
            system_parts.append(msg.content)
        elif msg.role == "user":
            contents.append({"role": "user", "parts": [{"text": msg.content}]})
        elif msg.role == "assistant":
            parts: list[dict[str, Any]] = []
            if msg.content:
                parts.append({"text": msg.content})
            for call in msg.tool_calls:
                fn_call: dict[str, Any] = {
                    "name": call.name,
                    "args": dict(call.arguments),
                }
                if call.call_id:
                    fn_call["id"] = call.call_id
                parts.append({"function_call": fn_call})
            contents.append({"role": "model", "parts": parts})
        elif msg.role == "tool":
            fn_resp: dict[str, Any] = {
                "name": msg.tool_name or "unknown_tool",
                "response": _safe_json_object(msg.content),
            }
            if msg.tool_call_id:
                fn_resp["id"] = msg.tool_call_id
            part = {"function_response": fn_resp}
            # Bundle parallel tool responses into a single `user` turn for Gemini.
            if (
                contents
                and contents[-1]["role"] == "user"
                and all("function_response" in p for p in contents[-1]["parts"])
            ):
                contents[-1]["parts"].append(part)
            else:
                contents.append({"role": "user", "parts": [part]})
    return "\n\n".join(system_parts), contents


def _parse_gemini_call(call: Any) -> ToolCall:
    name = getattr(call, "name", None)
    if not isinstance(name, str) or not name.strip():
        raise LLMProviderError("Gemini returned a function_call with empty name")
    return ToolCall(
        name=name.strip(),
        arguments=_coerce_arguments(getattr(call, "args", None)),
        call_id=str(getattr(call, "id", "") or ""),
    )


def _extract_gemini_text(response: Any, *, has_function_calls: bool) -> str:
    candidates = getattr(response, "candidates", None)
    if candidates:
        content = getattr(candidates[0], "content", None)
        parts = getattr(content, "parts", None) or ()
        text_parts = [
            str(p.text)
            for p in parts
            if getattr(p, "text", None) is not None
            and not getattr(p, "thought", False)
        ]
        return "".join(text_parts).strip()
    if has_function_calls:
        return ""
    return str(getattr(response, "text", None) or "").strip()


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
            raw = resp.read().decode("utf-8")
    except (http.client.HTTPException, OSError) as exc:
        raise LLMProviderError(f"Ollama request failed ({url}): {exc}") from exc
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise LLMProviderError(f"Invalid JSON from Ollama ({url}): {exc}") from exc
    if not isinstance(parsed, dict):
        raise LLMProviderError("Ollama response payload must be a JSON object")
    return parsed


def _coerce_arguments(raw: Any) -> dict[str, Any]:
    if raw is None:
        return {}
    if isinstance(raw, Mapping):
        return dict(raw)
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise LLMProviderError(f"Invalid JSON tool arguments: {raw}") from exc
        if not isinstance(parsed, dict):
            raise LLMProviderError("Tool arguments JSON must decode to an object")
        return parsed
    raise LLMProviderError(
        f"Unsupported tool arguments type: {type(raw).__name__}"
    )


def _safe_json_object(raw: str) -> dict[str, Any]:
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return {"output": raw}
    return parsed if isinstance(parsed, dict) else {"output": parsed}


def _require_non_empty(value: str, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")


def _require_http_url(value: str, field_name: str) -> None:
    _require_non_empty(value, field_name)
    parsed = urllib.parse.urlparse(value)
    if parsed.scheme not in _ALLOWED_URL_SCHEMES or not parsed.netloc:
        raise ValueError(
            f"{field_name} must be an http:// or https:// URL with a host"
        )
