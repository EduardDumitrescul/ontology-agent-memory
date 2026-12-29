"""Configuration loader and factories for the Operational Memory stack."""

from __future__ import annotations

import os
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from agent_memory.operational.agent import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OLLAMA_MODEL,
    FallbackLLMClient,
    GeminiLLMClient,
    LLMClient,
    OllamaLLMClient,
)
from agent_memory.operational.store import (
    DEFAULT_COSMOS_CONTAINER,
    DEFAULT_COSMOS_DATABASE,
    AzureCosmosStore,
    LocalCosmosStore,
    OntologyStore,
)
from agent_memory.operational.store.validation import require_non_empty

StoreBackend = Literal["local", "cosmos"]
LLMMode = Literal["auto", "gemini", "ollama"]

DEFAULT_COSMOS_ENDPOINT = "http://localhost:8081"
DEFAULT_ENV_FILE = Path(".env")

_VALID_BACKENDS = frozenset({"local", "cosmos"})
_VALID_LLM_MODES = frozenset({"auto", "gemini", "ollama"})
_TRUTHY_VALUES = frozenset({"1", "true", "yes", "on"})
_FALSY_VALUES = frozenset({"0", "false", "no", "off"})
_EXPORT_PREFIX_RE = re.compile(r"^export\s+")
_INLINE_COMMENT_RE = re.compile(r"\s+#")


@dataclass(frozen=True, slots=True)
class OperationalConfig:
    """Resolved runtime settings for Operational store and LLM adapters."""

    store_backend: StoreBackend = "local"
    cosmos_endpoint: str = DEFAULT_COSMOS_ENDPOINT
    cosmos_key: str = field(default="", repr=False)
    cosmos_database: str = DEFAULT_COSMOS_DATABASE
    cosmos_container: str = DEFAULT_COSMOS_CONTAINER
    cosmos_connection_verify: bool = True
    gemini_api_key: str = field(default="", repr=False)
    gemini_model: str = DEFAULT_GEMINI_MODEL
    ollama_base_url: str = DEFAULT_OLLAMA_BASE_URL
    ollama_model: str = DEFAULT_OLLAMA_MODEL

    def __post_init__(self) -> None:
        if self.store_backend not in _VALID_BACKENDS:
            raise ValueError(
                "store_backend must be 'local' or 'cosmos', "
                f"got {self.store_backend!r}"
            )
        require_non_empty(self.cosmos_endpoint, "cosmos_endpoint")
        require_non_empty(self.cosmos_database, "cosmos_database")
        require_non_empty(self.cosmos_container, "cosmos_container")
        require_non_empty(self.gemini_model, "gemini_model")
        require_non_empty(self.ollama_base_url, "ollama_base_url")
        require_non_empty(self.ollama_model, "ollama_model")
        if self.store_backend == "cosmos" and not self.cosmos_key.strip():
            raise ValueError(
                "COSMOS_KEY must be set when ONTOLOGY_STORE_BACKEND=cosmos"
            )


def parse_env_file(path: Path) -> dict[str, str]:
    """Parse a standard `.env` file into key/value pairs without extra deps."""
    values: dict[str, str] = {}
    for line_no, raw_line in enumerate(
        path.read_text(encoding="utf-8-sig").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        line = _EXPORT_PREFIX_RE.sub("", line, count=1)
        if "=" not in line:
            raise ValueError(
                f"Malformed line {line_no} in {path}: expected KEY=VALUE"
            )
        key, raw_val = line.split("=", 1)
        clean_key = key.strip()
        if not clean_key:
            raise ValueError(f"Empty key on line {line_no} in {path}")
        values[clean_key] = _parse_env_value(raw_val.strip(), path, line_no)
    return values


def load_operational_config(
    *,
    env_path: Path | None = DEFAULT_ENV_FILE,
    require_env_file: bool = False,
    environ: Mapping[str, str] | None = None,
    backend_override: StoreBackend | None = None,
) -> OperationalConfig:
    """Load config from `.env` merged with process environment variables.

    Process environment variables take precedence over `.env` entries.
    """
    merged: dict[str, str] = {}
    if env_path is not None:
        if env_path.is_file():
            merged.update(parse_env_file(env_path))
        elif require_env_file:
            raise FileNotFoundError(f"Env file not found: {env_path}")

    source_env = os.environ if environ is None else environ
    for key, value in source_env.items():
        if value.strip():
            merged[key] = value

    raw_backend = (
        backend_override
        if backend_override is not None
        else _env_or_default(merged, "ONTOLOGY_STORE_BACKEND", "local").lower()
    )
    if raw_backend not in _VALID_BACKENDS:
        raise ValueError(
            "ONTOLOGY_STORE_BACKEND must be 'local' or 'cosmos', "
            f"got {raw_backend!r}"
        )
    store_backend: StoreBackend = "local" if raw_backend == "local" else "cosmos"

    return OperationalConfig(
        store_backend=store_backend,
        cosmos_endpoint=_env_or_default(
            merged, "COSMOS_ENDPOINT", DEFAULT_COSMOS_ENDPOINT
        ),
        cosmos_key=merged.get("COSMOS_KEY", "").strip(),
        cosmos_database=_env_or_default(
            merged, "COSMOS_DATABASE", DEFAULT_COSMOS_DATABASE
        ),
        cosmos_container=_env_or_default(
            merged, "COSMOS_CONTAINER", DEFAULT_COSMOS_CONTAINER
        ),
        cosmos_connection_verify=_parse_bool_env(
            merged.get("COSMOS_CONNECTION_VERIFY"), default=True
        ),
        gemini_api_key=merged.get("GEMINI_API_KEY", "").strip(),
        gemini_model=_env_or_default(
            merged, "GEMINI_MODEL", DEFAULT_GEMINI_MODEL
        ),
        ollama_base_url=_env_or_default(
            merged, "OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL
        ),
        ollama_model=_env_or_default(
            merged, "OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL
        ),
    )


def build_store(
    config: OperationalConfig,
    *,
    cosmos_factory: Callable[..., OntologyStore] | None = None,
) -> OntologyStore:
    """Instantiate either `LocalCosmosStore` or `AzureCosmosStore` from config."""
    if config.store_backend == "local":
        return LocalCosmosStore()
    factory = (
        cosmos_factory
        if cosmos_factory is not None
        else AzureCosmosStore.from_connection
    )
    return factory(
        config.cosmos_endpoint,
        config.cosmos_key,
        database_name=config.cosmos_database,
        container_name=config.cosmos_container,
        connection_verify=config.cosmos_connection_verify,
    )


def build_llm_client(
    config: OperationalConfig,
    *,
    mode: LLMMode = "auto",
    gemini_factory: Callable[[str, str], LLMClient] | None = None,
) -> LLMClient:
    """Instantiate Gemini, Ollama, or Gemini->Ollama fallback from config."""
    if mode not in _VALID_LLM_MODES:
        raise ValueError(
            f"llm mode must be one of 'auto', 'gemini', 'ollama', got {mode!r}"
        )
    if mode == "ollama":
        return OllamaLLMClient(
            base_url=config.ollama_base_url, model=config.ollama_model
        )

    make_gemini = (
        gemini_factory if gemini_factory is not None else _default_gemini_client
    )
    if mode == "gemini":
        if not config.gemini_api_key:
            raise ValueError(
                "GEMINI_API_KEY must be set in .env or environment for --llm gemini"
            )
        return make_gemini(config.gemini_api_key, config.gemini_model)

    # Auto mode: Gemini primary with Ollama fallback when key is present;
    # otherwise fall straight back to local Ollama.
    ollama = OllamaLLMClient(
        base_url=config.ollama_base_url, model=config.ollama_model
    )
    if not config.gemini_api_key:
        return ollama
    gemini = make_gemini(config.gemini_api_key, config.gemini_model)
    return FallbackLLMClient(gemini, ollama)


def _default_gemini_client(api_key: str, model: str) -> LLMClient:
    return GeminiLLMClient(api_key, model=model)


def _env_or_default(env: Mapping[str, str], key: str, default: str) -> str:
    raw = env.get(key, "").strip()
    return raw if raw else default


def _parse_env_value(raw_val: str, path: Path, line_no: int) -> str:
    if not raw_val:
        return ""
    if raw_val[0] == "'":
        end_idx = raw_val.find("'", 1)
        if end_idx == -1:
            raise ValueError(f"Unclosed quote on line {line_no} in {path}")
        trailing = raw_val[end_idx + 1 :].strip()
        if trailing and not trailing.startswith("#"):
            raise ValueError(
                f"Unexpected trailing text after quote on line {line_no} in {path}"
            )
        return raw_val[1:end_idx]
    if raw_val[0] == '"':
        return _parse_double_quoted(raw_val, path, line_no)
    return _INLINE_COMMENT_RE.split(raw_val, maxsplit=1)[0].strip()


def _parse_double_quoted(raw_val: str, path: Path, line_no: int) -> str:
    chars: list[str] = []
    idx = 1
    while idx < len(raw_val):
        ch = raw_val[idx]
        if ch == "\\" and idx + 1 < len(raw_val):
            nxt = raw_val[idx + 1]
            if nxt in ('"', "\\"):
                chars.append(nxt)
            else:
                chars.append("\\")
                chars.append(nxt)
            idx += 2
            continue
        if ch == '"':
            trailing = raw_val[idx + 1 :].strip()
            if trailing and not trailing.startswith("#"):
                raise ValueError(
                    "Unexpected trailing text after quote on "
                    f"line {line_no} in {path}"
                )
            return "".join(chars)
        chars.append(ch)
        idx += 1
    raise ValueError(f"Unclosed quote on line {line_no} in {path}")


def _parse_bool_env(raw: str | None, *, default: bool) -> bool:
    if raw is None or not raw.strip():
        return default
    lowered = raw.strip().lower()
    if lowered in _TRUTHY_VALUES:
        return True
    if lowered in _FALSY_VALUES:
        return False
    raise ValueError(f"Invalid boolean setting: {raw!r}")
