"""Shared deterministic LLMClient fakes for operational agent tests."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from agent_memory.operational.agent import AgentMessage, LLMResponse, ToolSpec


class ScriptedLLMClient:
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


class FailingLLMClient:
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
