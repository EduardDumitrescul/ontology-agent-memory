"""Unit tests for the Operational Memory demo prompt catalog and CLI."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pytest
from operational.agent.fakes import ScriptedLLMClient

from agent_memory.operational.agent import LLMResponse, ToolCall
from agent_memory.operational.config import OperationalConfig
from agent_memory.operational.demo import (
    DEFAULT_PROMPTS_PATH,
    DemoPrompt,
    load_demo_prompts,
    main,
)
from agent_memory.operational.store import LocalCosmosStore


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
