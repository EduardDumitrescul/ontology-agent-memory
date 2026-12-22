"""Gemini API free-tier LLMClient adapter (`gemini-2.5-flash`)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from agent_memory.operational.agent.protocols import (
    DEFAULT_GEMINI_MODEL,
    AgentMessage,
    LLMProviderError,
    LLMResponse,
    ToolCall,
    ToolSpec,
    coerce_tool_arguments,
    require_non_empty,
)


class GeminiLLMClient:
    """`LLMClient` backed by the Google GenAI SDK (`gemini-2.5-flash` free tier)."""

    def __init__(
        self,
        api_key: str,
        *,
        model: str = DEFAULT_GEMINI_MODEL,
        client: Any | None = None,
    ) -> None:
        require_non_empty(api_key, "api_key")
        require_non_empty(model, "model")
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
        except Exception as exc:
            if (
                isinstance(exc, ValueError | TypeError)
                and not _is_validation_error(exc)
            ):
                raise
            raise LLMProviderError(
                f"Gemini request failed ({self._model}): {exc}"
            ) from exc

        parsed_calls = _extract_gemini_calls(response)
        text = _extract_gemini_text(response, has_function_calls=bool(parsed_calls))
        if not text and not parsed_calls:
            raise LLMProviderError(
                f"Gemini returned empty response ({self._model})"
            )
        return LLMResponse(text=text, tool_calls=parsed_calls, model=self._model)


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
    # Use parameters_json_schema for standard lowercase JSON Schema; omit for
    # 0-arg tools because Gemini rejects OBJECT schemas with empty `properties`.
    if spec.parameters.get("properties"):
        decl["parameters_json_schema"] = dict(spec.parameters)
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
                part_dict: dict[str, Any] = {"function_call": fn_call}
                if call.thought_signature:
                    part_dict["thought_signature"] = call.thought_signature
                parts.append(part_dict)
            # Gemini rejects empty `parts: []`; skip blank assistant messages.
            if parts:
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


def _extract_gemini_calls(response: Any) -> tuple[ToolCall, ...]:
    candidates = getattr(response, "candidates", None)
    if candidates:
        content = getattr(candidates[0], "content", None)
        parts = getattr(content, "parts", None) or ()
        part_calls: list[ToolCall] = []
        for part in parts:
            fn_call = getattr(part, "function_call", None)
            if fn_call is not None:
                raw_sig = getattr(part, "thought_signature", None)
                sig = raw_sig if isinstance(raw_sig, bytes) and raw_sig else None
                part_calls.append(
                    _parse_gemini_call(fn_call, thought_signature=sig)
                )
        if part_calls:
            return tuple(part_calls)
    raw_calls = getattr(response, "function_calls", None) or ()
    return tuple(_parse_gemini_call(call) for call in raw_calls)


def _parse_gemini_call(
    call: Any, *, thought_signature: bytes | None = None
) -> ToolCall:
    name = getattr(call, "name", None)
    if not isinstance(name, str) or not name.strip():
        raise LLMProviderError("Gemini returned a function_call with empty name")
    return ToolCall(
        name=name.strip(),
        arguments=coerce_tool_arguments(getattr(call, "args", None)),
        call_id=str(getattr(call, "id", "") or ""),
        thought_signature=thought_signature,
    )


def _is_validation_error(exc: Exception) -> bool:
    return any(cls.__name__ == "ValidationError" for cls in type(exc).__mro__)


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


def _safe_json_object(raw: str) -> dict[str, Any]:
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return {"output": raw}
    return parsed if isinstance(parsed, dict) else {"output": parsed}
