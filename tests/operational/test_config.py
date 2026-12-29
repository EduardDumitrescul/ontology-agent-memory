"""Unit tests for Operational `.env` config loader and store/LLM factories."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from operational.agent.fakes import ScriptedLLMClient
from operational.store.fake_cosmos import FAKE_MATCH_CONDITION, FakeCosmosContainer

from agent_memory.operational.agent import FallbackLLMClient, OllamaLLMClient
from agent_memory.operational.config import (
    OperationalConfig,
    build_llm_client,
    build_store,
    load_operational_config,
    parse_env_file,
)
from agent_memory.operational.store import AzureCosmosStore, LocalCosmosStore


class TestEnvParsingAndConfig:
    def test_parse_env_file_handles_bom_comments_quotes_escapes_and_export(
        self, tmp_path: Path
    ) -> None:
        env_file = tmp_path / ".env"
        env_file.write_text(
            "\ufeff"
            "# Comment line\n"
            "GEMINI_API_KEY='secret#key' # trailing comment\n"
            'export\tOLLAMA_MODEL="gemma4:e4b"\n'
            'export   QUOTED_MSG="say \\"hi\\" \\\\ ok" # comment\n'
            'TRAILING_SLASH="abc\\\\"\n'
            "ONTOLOGY_STORE_BACKEND = local # inline comment\n"
            "RAW_HASH_VALUE=abc#123\n"
            "COSMOS_KEY=\n",
            encoding="utf-8",
        )

        parsed = parse_env_file(env_file)

        assert parsed == {
            "GEMINI_API_KEY": "secret#key",
            "OLLAMA_MODEL": "gemma4:e4b",
            "QUOTED_MSG": 'say "hi" \\ ok',
            "TRAILING_SLASH": "abc\\",
            "ONTOLOGY_STORE_BACKEND": "local",
            "RAW_HASH_VALUE": "abc#123",
            "COSMOS_KEY": "",
        }

    @pytest.mark.parametrize(
        "bad_line",
        [
            "NO_EQUALS_SIGN",
            "=missing_key",
            'UNCLOSED="abc',
            'UNCLOSED_ESCAPED="abc\\"',
            'TRAILING="abc" extra',
        ],
    )
    def test_parse_env_file_rejects_malformed_lines(
        self, tmp_path: Path, bad_line: str
    ) -> None:
        env_file = tmp_path / ".env"
        env_file.write_text(bad_line + "\n", encoding="utf-8")

        with pytest.raises(ValueError):
            parse_env_file(env_file)

    def test_load_operational_config_merges_env_file_and_ignores_blank_environ(
        self, tmp_path: Path
    ) -> None:
        env_file = tmp_path / ".env"
        env_file.write_text(
            "GEMINI_API_KEY=from-file\n"
            "OLLAMA_MODEL=file-model\n"
            "ONTOLOGY_STORE_BACKEND=local\n",
            encoding="utf-8",
        )

        cfg = load_operational_config(
            env_path=env_file,
            environ={"GEMINI_API_KEY": "   ", "OLLAMA_MODEL": "proc-model"},
        )

        assert cfg.gemini_api_key == "from-file"
        assert cfg.ollama_model == "proc-model"

    def test_load_operational_config_uses_defaults_when_optional_env_missing(
        self, tmp_path: Path
    ) -> None:
        cfg = load_operational_config(
            env_path=tmp_path / "missing.env",
            require_env_file=False,
            environ={},
        )

        assert cfg.store_backend == "local"
        assert cfg.cosmos_connection_verify is True
        assert cfg.gemini_api_key == ""

    def test_load_operational_config_fails_fast_when_required_env_missing(
        self, tmp_path: Path
    ) -> None:
        with pytest.raises(FileNotFoundError, match="missing.env"):
            load_operational_config(
                env_path=tmp_path / "missing.env",
                require_env_file=True,
                environ={},
            )

    def test_load_operational_config_supports_cosmos_backend_and_override(
        self, tmp_path: Path
    ) -> None:
        env_file = tmp_path / ".env"
        env_file.write_text(
            "ONTOLOGY_STORE_BACKEND=local\n"
            "COSMOS_ENDPOINT=http://localhost:8081\n"
            "COSMOS_KEY=local-emul-key\n"
            "COSMOS_DATABASE=custom_db\n"
            "COSMOS_CONTAINER=custom_col\n",
            encoding="utf-8",
        )

        cfg = load_operational_config(
            env_path=env_file, environ={}, backend_override="cosmos"
        )

        assert cfg.store_backend == "cosmos"
        assert cfg.cosmos_key == "local-emul-key"
        assert cfg.cosmos_database == "custom_db"
        assert cfg.cosmos_container == "custom_col"

    @pytest.mark.parametrize(
        ("raw_bool", "expected"),
        [
            ("1", True),
            ("true", True),
            ("TRUE", True),
            ("yes", True),
            ("on", True),
            ("", True),
            ("0", False),
            ("false", False),
            ("FALSE", False),
            ("no", False),
            ("off", False),
        ],
    )
    def test_load_operational_config_parses_connection_verify_booleans(
        self, tmp_path: Path, raw_bool: str, expected: bool
    ) -> None:
        env_file = tmp_path / ".env"
        env_file.write_text(
            f"COSMOS_CONNECTION_VERIFY={raw_bool}\n", encoding="utf-8"
        )

        cfg = load_operational_config(env_path=env_file, environ={})

        assert cfg.cosmos_connection_verify is expected

    def test_operational_config_repr_redacts_secrets(self) -> None:
        cfg = OperationalConfig(
            store_backend="cosmos",
            cosmos_key="super-secret-cosmos-key",
            gemini_api_key="AIza-super-secret-gemini-key",
        )

        rendered = repr(cfg)

        assert "super-secret-cosmos-key" not in rendered
        assert "AIza-super-secret-gemini-key" not in rendered

    @pytest.mark.parametrize(
        ("env_map", "match"),
        [
            ({"ONTOLOGY_STORE_BACKEND": "postgres"}, "local"),
            ({"ONTOLOGY_STORE_BACKEND": "cosmos"}, "COSMOS_KEY"),
            ({"COSMOS_CONNECTION_VERIFY": "maybe"}, "boolean"),
        ],
    )
    def test_load_operational_config_rejects_invalid_values(
        self, tmp_path: Path, env_map: dict[str, str], match: str
    ) -> None:
        with pytest.raises(ValueError, match=match):
            load_operational_config(
                env_path=tmp_path / "missing.env", environ=env_map
            )


class TestStoreAndLlmBuilders:
    def test_build_store_returns_local_store_for_local_backend(self) -> None:
        store = build_store(OperationalConfig(store_backend="local"))

        assert isinstance(store, LocalCosmosStore)

    def test_build_store_wires_cosmos_connection_arguments(self) -> None:
        recorded: dict[str, Any] = {}

        def _fake_factory(endpoint: str, key: str, **kwargs: Any) -> Any:
            recorded["endpoint"] = endpoint
            recorded["key"] = key
            recorded.update(kwargs)
            return AzureCosmosStore(
                FakeCosmosContainer(), match_condition=FAKE_MATCH_CONDITION
            )

        cfg = OperationalConfig(
            store_backend="cosmos",
            cosmos_endpoint="http://localhost:8081",
            cosmos_key="emul-key",
            cosmos_database="demo_db",
            cosmos_container="demo_col",
            cosmos_connection_verify=False,
        )
        store = build_store(cfg, cosmos_factory=_fake_factory)

        assert isinstance(store, AzureCosmosStore)
        assert recorded == {
            "endpoint": "http://localhost:8081",
            "key": "emul-key",
            "database_name": "demo_db",
            "container_name": "demo_col",
            "connection_verify": False,
        }

    def test_build_llm_client_auto_falls_back_to_ollama_when_key_absent(self) -> None:
        llm = build_llm_client(
            OperationalConfig(gemini_api_key="", ollama_model="custom-ollama"),
            mode="auto",
        )

        assert isinstance(llm, OllamaLLMClient)
        assert llm.model_name == "custom-ollama"

    def test_build_llm_client_wires_gemini_and_fallback_via_factory(self) -> None:
        created: list[tuple[str, str]] = []

        def _fake_gemini(api_key: str, model: str) -> ScriptedLLMClient:
            created.append((api_key, model))
            return ScriptedLLMClient([], model=model)

        cfg = OperationalConfig(
            gemini_api_key="test-key",
            gemini_model="gemini-custom",
            ollama_model="ollama-custom",
        )

        auto_llm = build_llm_client(cfg, mode="auto", gemini_factory=_fake_gemini)
        gemini_only = build_llm_client(
            cfg, mode="gemini", gemini_factory=_fake_gemini
        )
        ollama_only = build_llm_client(
            cfg, mode="ollama", gemini_factory=_fake_gemini
        )

        assert isinstance(auto_llm, FallbackLLMClient)
        assert auto_llm.model_name == "gemini-custom"
        assert isinstance(gemini_only, ScriptedLLMClient)
        assert isinstance(ollama_only, OllamaLLMClient)
        assert ollama_only.model_name == "ollama-custom"
        assert created == [
            ("test-key", "gemini-custom"),
            ("test-key", "gemini-custom"),
        ]

    @pytest.mark.parametrize(
        ("mode", "match"),
        [("gemini", "GEMINI_API_KEY"), ("unknown", "llm mode")],
    )
    def test_build_llm_client_rejects_invalid_mode_or_missing_key(
        self, mode: Any, match: str
    ) -> None:
        with pytest.raises(ValueError, match=match):
            build_llm_client(OperationalConfig(gemini_api_key=""), mode=mode)
