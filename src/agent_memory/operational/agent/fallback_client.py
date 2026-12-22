"""Primary-to-fallback resilient `LLMClient` composition wrapper."""

from __future__ import annotations

from collections.abc import Sequence

from agent_memory.operational.agent.protocols import (
    AgentMessage,
    LLMClient,
    LLMProviderError,
    LLMResponse,
    ToolSpec,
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
