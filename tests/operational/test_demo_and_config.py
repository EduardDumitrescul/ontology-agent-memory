"""Unit tests for Operational `.env` config loader, prompt catalog, and demo CLI."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pytest
from operational.agent.fakes import ScriptedLLMClient
from operational.store.fake_cosmos import FAKE_MATCH_CONDITION, FakeCosmosContainer

from agent_memory.operational.agent import (
    FallbackLLMClient,
    LLMResponse,
    OllamaLLMClient,
    ToolCall,
)
from agent_memory.operational.config import (
    OperationalConfig,
    build_llm_client,
    build_store,
    load_operational_config,
    parse_env_file,
)
from agent_memory.operational.demo import (
    DEFAULT_PROMPTS_PATH,
    DemoPrompt,
    load_demo_prompts,
    main,
)
from agent_memory.operational.store import AzureCosmosStore, LocalCosmosStore


class TestEnvParsingAndConfig:
    def test_parse_env_file_handles_bom_comments_quotes_and_hash_in_values(
        self, tmp_path: Path
    ) -> None:
        env_file = tmp_path / ".env"
        env_file.write_text(
            "\ufeff"
            "# Comment line\n"
            "GEMINI_API_KEY='secret#key' # trailing comment\n"
            'export OLLAMA_MODEL="gemma4:e4b"\n'
            "ONTOLOGY_STORE_BACKEND = local # inline comment\n"
            "RAW_HASH_VALUE=abc#123\n"
            "COSMOS_KEY=\n",
            encoding="utf-8",
        )

        parsed = parse_env_file(env_file)

        assert parsed == {
            "GEMINI_API_KEY": "secret#key",
            "OLLAMA_MODEL": "gemma4:e4b",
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


class TestDemoCatalogAndCli:
    def test_default_prompt_catalog_loads_valid_unique_cases(self) -> None:
        prompts = load_demo_prompts(DEFAULT_PROMPTS_PATH)

        assert len(prompts) >= 6
        assert all(isinstance(p, DemoPrompt) for p in prompts)
        assert {p.category for p in prompts} >= {"A", "B", "C"}

    @pytest.mark.parametrize(
        "payload",
        [
            "[]",
            "{}",
            '["not-an-object"]',
            '[{"id": 1, "category": "A"}]',
            json.dumps(
                [
                    {
                        "id": 1,
                        "category": "A",
                        "title": "One",
                        "description": "Desc",
                        "prompt": "P1",
                    },
                    {
                        "id": 1,
                        "category": "B",
                        "title": "Dup",
                        "description": "Desc",
                        "prompt": "P2",
                    },
                ]
            ),
        ],
    )
    def test_load_demo_prompts_rejects_invalid_catalog_shapes(
        self, tmp_path: Path, payload: str
    ) -> None:
        bad_catalog = tmp_path / "prompts.json"
        bad_catalog.write_text(payload, encoding="utf-8")

        with pytest.raises(ValueError):
            load_demo_prompts(bad_catalog)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"id": 0},
            {"id": True},
            {"category": " "},
            {"title": ""},
            {"description": " "},
            {"prompt": ""},
        ],
    )
    def test_demo_prompt_rejects_invalid_fields(
        self, kwargs: dict[str, Any]
    ) -> None:
        defaults: dict[str, Any] = {
            "id": 1,
            "category": "A",
            "title": "Title",
            "description": "Desc",
            "prompt": "Run check",
        }
        defaults.update(kwargs)
        with pytest.raises(ValueError):
            DemoPrompt(**defaults)

    def test_cli_list_redacts_secrets_and_prints_cases(
        self, tmp_path: Path
    ) -> None:
        env_file = tmp_path / ".env"
        env_file.write_text(
            "ONTOLOGY_STORE_BACKEND=cosmos\n"
            "COSMOS_KEY=secret-cosmos-token\n"
            "GEMINI_API_KEY=secret-gemini-token\n",
            encoding="utf-8",
        )
        out, err = io.StringIO(), io.StringIO()

        code = main(
            ["--env", str(env_file), "--list"],
            out=out,
            err=err,
            environ={},
        )

        output = out.getvalue()
        assert code == 0
        assert err.getvalue() == ""
        assert "Store backend:  cosmos" in output
        assert "Gemini key: configured" in output
        assert "secret-cosmos-token" not in output
        assert "secret-gemini-token" not in output
        assert "[1]" in output
        assert "[8]" in output

    def test_cli_with_no_flags_defaults_to_catalog_even_without_env_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        out, err = io.StringIO(), io.StringIO()

        code = main([], out=out, err=err, environ={})

        assert code == 0
        assert err.getvalue() == ""
        assert "Saved Demo Cases" in out.getvalue()

    def test_cli_explicit_missing_env_file_returns_error(
        self, tmp_path: Path
    ) -> None:
        out, err = io.StringIO(), io.StringIO()

        code = main(
            ["--env", str(tmp_path / "does_not_exist.env"), "--list"],
            out=out,
            err=err,
            environ={},
        )

        assert code == 1
        assert "Env file not found" in err.getvalue()

    def test_cli_scorecard_executes_all_12_scenarios_with_backend_override(
        self, tmp_path: Path
    ) -> None:
        env_file = tmp_path / ".env"
        env_file.write_text(
            "ONTOLOGY_STORE_BACKEND=local\nCOSMOS_KEY=emul-key\n",
            encoding="utf-8",
        )
        seen_backends: list[str] = []

        def _fake_store_builder(cfg: OperationalConfig) -> LocalCosmosStore:
            seen_backends.append(cfg.store_backend)
            return LocalCosmosStore()

        out, err = io.StringIO(), io.StringIO()
        code = main(
            [
                "--env",
                str(env_file),
                "--backend",
                "cosmos",
                "--seed",
                "99",
                "--scorecard",
            ],
            out=out,
            err=err,
            environ={},
            store_builder=_fake_store_builder,
        )

        assert code == 0
        assert err.getvalue() == ""
        assert seen_backends == ["cosmos"]
        assert "Backend: cosmos | Seed: 99" in out.getvalue()
        assert "| 1 | A |" in out.getvalue()
        assert "| 12 | C |" in out.getvalue()

    def test_cli_case_runs_agent_with_injected_llm_and_prints_telemetry(
        self, tmp_path: Path
    ) -> None:
        env_file = tmp_path / ".env"
        env_file.write_text("ONTOLOGY_STORE_BACKEND=local\n", encoding="utf-8")
        fake_llm = ScriptedLLMClient(
            [
                lambda _msgs: LLMResponse(
                    tool_calls=(
                        ToolCall(
                            "get_incident_context",
                            {"incident_id": "inc-002"},
                            call_id="c-1",
                        ),
                    )
                ),
                lambda _msgs: LLMResponse(text="inc-002 is BREACHED on svc-gateway."),
            ]
        )
        out, err = io.StringIO(), io.StringIO()

        code = main(
            ["--env", str(env_file), "--case", "1"],
            out=out,
            err=err,
            environ={},
            store_builder=lambda _cfg: LocalCosmosStore(),
            llm_builder=lambda _cfg, _mode: fake_llm,
        )

        assert code == 0
        assert err.getvalue() == ""
        output = out.getvalue()
        assert "inc-002 is BREACHED on svc-gateway." in output
        assert "get_incident_context" in output
        assert "Total RU:" in output

    def test_cli_custom_prompt_runs_agent(self, tmp_path: Path) -> None:
        env_file = tmp_path / ".env"
        env_file.write_text("ONTOLOGY_STORE_BACKEND=local\n", encoding="utf-8")
        fake_llm = ScriptedLLMClient(
            [
                lambda _msgs: LLMResponse(
                    text="Operational tools do not run 30-day MTTR."
                )
            ]
        )
        out, err = io.StringIO(), io.StringIO()

        code = main(
            ["--env", str(env_file), "--prompt", "Compute 30-day MTTR"],
            out=out,
            err=err,
            environ={},
            store_builder=lambda _cfg: LocalCosmosStore(),
            llm_builder=lambda _cfg, _mode: fake_llm,
        )

        assert code == 0
        assert "Custom Prompt" in out.getvalue()
        assert "Operational tools do not run 30-day MTTR." in out.getvalue()

    @pytest.mark.parametrize(
        ("extra_args", "expected_err"),
        [
            (["--case", "999"], "Unknown --case 999"),
            (["--prompt", "   "], "prompt"),
            (["--case", "1", "--llm", "gemini"], "GEMINI_API_KEY"),
        ],
    )
    def test_cli_fails_fast_before_connecting_store_on_invalid_invocation(
        self, tmp_path: Path, extra_args: list[str], expected_err: str
    ) -> None:
        env_file = tmp_path / ".env"
        env_file.write_text("ONTOLOGY_STORE_BACKEND=local\n", encoding="utf-8")
        store_called = False

        def _should_not_connect(_cfg: OperationalConfig) -> LocalCosmosStore:
            nonlocal store_called
            store_called = True
            return LocalCosmosStore()

        out, err = io.StringIO(), io.StringIO()
        code = main(
            ["--env", str(env_file), *extra_args],
            out=out,
            err=err,
            environ={},
            store_builder=_should_not_connect,
        )

        assert code == 1
        assert expected_err in err.getvalue()
        assert store_called is False

    def test_cli_reports_store_runtime_error_with_nonzero_exit(
        self, tmp_path: Path
    ) -> None:
        env_file = tmp_path / ".env"
        env_file.write_text("ONTOLOGY_STORE_BACKEND=local\n", encoding="utf-8")

        def _failing_store(_cfg: OperationalConfig) -> LocalCosmosStore:
            raise RuntimeError("cosmos unreachable")

        out, err = io.StringIO(), io.StringIO()
        code = main(
            ["--env", str(env_file), "--scorecard"],
            out=out,
            err=err,
            environ={},
            store_builder=_failing_store,
        )

        assert code == 1
        assert "Error: cosmos unreachable" in err.getvalue()
