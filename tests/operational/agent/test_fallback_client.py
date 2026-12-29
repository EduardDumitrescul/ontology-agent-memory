"""Unit tests for FallbackLLMClient resilience and state semantics."""

from __future__ import annotations

from collections.abc import Sequence

import pytest
from operational.agent.fakes import FailingLLMClient, ScriptedLLMClient

from agent_memory.operational.agent import (
    AgentMessage,
    FallbackLLMClient,
    LLMProviderError,
    LLMResponse,
)


class TestFallbackLLMClient:
    def test_recovers_back_to_primary_after_transient_fallback(self) -> None:
        def _fail_once(_m: Sequence[AgentMessage]) -> LLMResponse:
            raise LLMProviderError("429 quota exceeded")

        def _succeed(_m: Sequence[AgentMessage]) -> LLMResponse:
            return LLMResponse(text="from gemini", model="gemini-2.5-flash")

        primary = ScriptedLLMClient(
            [_fail_once, _succeed], model="gemini-2.5-flash"
        )
        fallback = ScriptedLLMClient(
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
            FailingLLMClient(LLMProviderError("gemini down"), model="gemini"),
            FailingLLMClient(OSError("ollama down"), model="ollama"),
        )

        with pytest.raises(OSError, match="ollama down"):
            client.complete([AgentMessage(role="user", content="Hi")], ())

        assert client.used_fallback is False
        assert client.model_name == "gemini"

    def test_propagates_non_transient_value_error_without_fallback(self) -> None:
        fallback = ScriptedLLMClient(
            [lambda _m: LLMResponse(text="should not run")], model="gemma4:e4b"
        )
        client = FallbackLLMClient(
            FailingLLMClient(ValueError("programming bug")), fallback
        )

        with pytest.raises(ValueError, match="programming bug"):
            client.complete([AgentMessage(role="user", content="Hi")], ())
