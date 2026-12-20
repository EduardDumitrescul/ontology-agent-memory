"""Support Agent orchestrator (Gemini free tier primary, local Ollama fallback)."""

from agent_memory.operational.agent.clients import (
    DEFAULT_HTTP_TIMEOUT_S,
    FallbackLLMClient,
    GeminiLLMClient,
    JsonPoster,
    OllamaLLMClient,
)
from agent_memory.operational.agent.protocols import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_MAX_TURNS,
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OLLAMA_MODEL,
    AgentMessage,
    AgentRunResult,
    LLMClient,
    LLMProviderError,
    LLMResponse,
    MessageRole,
    ToolCall,
    ToolSpec,
    ToolTrace,
)
from agent_memory.operational.agent.runner import MCP_TOOL_SPECS, SupportAgent

__all__ = [
    "AgentMessage",
    "AgentRunResult",
    "DEFAULT_GEMINI_MODEL",
    "DEFAULT_HTTP_TIMEOUT_S",
    "DEFAULT_MAX_TURNS",
    "DEFAULT_OLLAMA_BASE_URL",
    "DEFAULT_OLLAMA_MODEL",
    "FallbackLLMClient",
    "GeminiLLMClient",
    "JsonPoster",
    "LLMClient",
    "LLMProviderError",
    "LLMResponse",
    "MCP_TOOL_SPECS",
    "MessageRole",
    "OllamaLLMClient",
    "SupportAgent",
    "ToolCall",
    "ToolSpec",
    "ToolTrace",
]
