"""Protocols, exceptions, shared helpers, and DTOs for the Support Agent."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_OLLAMA_MODEL = "gemma4:e4b"
DEFAULT_MAX_TURNS = 8

MessageRole = Literal["system", "user", "assistant", "tool"]


class LLMProviderError(RuntimeError):
    """Raised when an LLM provider fails (quota, network, or malformed payload)."""


@dataclass(frozen=True, slots=True)
class ToolSpec:
    """JSON-schema description of an MCP tool exposed to an LLM client."""

    name: str
    description: str
    parameters: Mapping[str, Any]

    def __post_init__(self) -> None:
        require_non_empty(self.name, "name")
        require_non_empty(self.description, "description")


@dataclass(frozen=True, slots=True)
class ToolCall:
    """A single tool invocation requested by an LLM."""

    name: str
    arguments: Mapping[str, Any]
    call_id: str = ""
    thought_signature: bytes | None = None

    def __post_init__(self) -> None:
        require_non_empty(self.name, "name")
        if (
            self.thought_signature is not None
            and not isinstance(self.thought_signature, bytes)
        ):
            raise ValueError("thought_signature must be bytes or None")


@dataclass(frozen=True, slots=True)
class ToolTrace:
    """Observed execution trace and telemetry for one MCP tool invocation."""

    name: str
    arguments: Mapping[str, Any]
    result: Mapping[str, Any]
    duration_ms: float
    ru_charge: float
    status: str

    def __post_init__(self) -> None:
        require_non_empty(self.name, "name")
        require_non_empty(self.status, "status")
        _require_non_negative_finite(self.duration_ms, "duration_ms")
        _require_non_negative_finite(self.ru_charge, "ru_charge")


@dataclass(frozen=True, slots=True)
class AgentMessage:
    """Provider-agnostic conversation turn exchanged with an `LLMClient`."""

    role: MessageRole
    content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    tool_name: str | None = None
    tool_call_id: str | None = None


@dataclass(frozen=True, slots=True)
class LLMResponse:
    """Single-turn output from an `LLMClient`: either text, tool calls, or both."""

    text: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    model: str = ""

    def __post_init__(self) -> None:
        if not self.text.strip() and not self.tool_calls:
            raise ValueError("LLMResponse must contain non-empty text or tool_calls")


@dataclass(frozen=True, slots=True)
class AgentRunResult:
    """Final answer and execution telemetry produced by `SupportAgent.run`."""

    answer: str
    tool_traces: tuple[ToolTrace, ...]
    total_latency_ms: float
    store_latency_ms: float
    total_ru: float
    turns: int
    model: str
    conflict_count: int = 0

    def __post_init__(self) -> None:
        require_non_empty(self.answer, "answer")
        _require_non_negative_finite(self.total_latency_ms, "total_latency_ms")
        _require_non_negative_finite(self.store_latency_ms, "store_latency_ms")
        _require_non_negative_finite(self.total_ru, "total_ru")
        if (
            isinstance(self.turns, bool)
            or not isinstance(self.turns, int)
            or self.turns <= 0
        ):
            raise ValueError("turns must be a positive integer")
        if (
            isinstance(self.conflict_count, bool)
            or not isinstance(self.conflict_count, int)
            or self.conflict_count < 0
        ):
            raise ValueError("conflict_count must be non-negative")


class LLMClient(Protocol):
    """Contract shared by Gemini, Ollama, fallback, and fake LLM adapters."""

    @property
    def model_name(self) -> str:
        """Identifier of the backing model."""
        ...

    def complete(
        self,
        messages: Sequence[AgentMessage],
        tools: Sequence[ToolSpec],
    ) -> LLMResponse:
        """Execute one chat/tool-calling completion turn."""
        ...


def require_non_empty(value: Any, field_name: str) -> None:
    """Raise ValueError if `value` is not a non-empty string."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")


def coerce_tool_arguments(raw: Any) -> dict[str, Any]:
    """Normalize provider tool-call arguments (mapping, JSON str, or None)."""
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


def _require_non_negative_finite(value: float, field_name: str) -> None:
    if isinstance(value, bool) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{field_name} must be a non-negative finite number")
