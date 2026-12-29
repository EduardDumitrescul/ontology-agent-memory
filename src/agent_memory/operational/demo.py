"""Interactive CLI demo runner for Option A (Operational Memory + MCP + Agent)."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

from agent_memory.data.generator import (
    DEFAULT_REFERENCE_TIME,
    GeneratorConfig,
    generate_dataset,
)
from agent_memory.data.ground_truth import GroundTruthConfig, compute_ground_truth
from agent_memory.eval import evaluate_operational, format_scorecard
from agent_memory.operational.agent import (
    AgentRunResult,
    LLMClient,
    SupportAgent,
)
from agent_memory.operational.config import (
    DEFAULT_ENV_FILE,
    LLMMode,
    OperationalConfig,
    build_llm_client,
    build_store,
    load_operational_config,
)
from agent_memory.operational.mcp import OntologyMcpTools
from agent_memory.operational.store import OntologyStore
from agent_memory.operational.store.validation import (
    require_non_empty,
    require_positive_int,
)

DEFAULT_PROMPTS_PATH = Path(__file__).with_name("demo_prompts.json")
DEFAULT_DEMO_SEED = GeneratorConfig().seed
_REQUIRED_PROMPT_KEYS = ("id", "category", "title", "description", "prompt")


@dataclass(frozen=True, slots=True)
class DemoPrompt:
    """A single curated presentation prompt stored in `demo_prompts.json`."""

    id: int
    category: str
    title: str
    description: str
    prompt: str

    def __post_init__(self) -> None:
        require_positive_int(self.id, "id")
        require_non_empty(self.category, "category")
        require_non_empty(self.title, "title")
        require_non_empty(self.description, "description")
        require_non_empty(self.prompt, "prompt")


def load_demo_prompts(
    path: Path = DEFAULT_PROMPTS_PATH,
) -> tuple[DemoPrompt, ...]:
    """Load and validate the curated demo prompt catalog from JSON."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"Prompt catalog {path} must be a non-empty JSON list")
    prompts: list[DemoPrompt] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(f"Prompt entry #{idx} in {path} must be a JSON object")
        missing = [k for k in _REQUIRED_PROMPT_KEYS if k not in item]
        if missing:
            raise ValueError(
                f"Prompt entry #{idx} in {path} missing keys: {', '.join(missing)}"
            )
        prompts.append(
            DemoPrompt(
                id=item["id"],
                category=item["category"],
                title=item["title"],
                description=item["description"],
                prompt=item["prompt"],
            )
        )
    ids = [p.id for p in prompts]
    if len(set(ids)) != len(ids):
        raise ValueError(f"Duplicate prompt id in {path}")
    return tuple(prompts)


def run_scorecard(store: OntologyStore, *, seed: int = DEFAULT_DEMO_SEED) -> str:
    """Seed `store`, execute the 12-scenario evaluator, and format a table."""
    dataset = generate_dataset(config=GeneratorConfig(seed=seed))
    cfg = GroundTruthConfig(reference_time=DEFAULT_REFERENCE_TIME)
    gt = compute_ground_truth(dataset, cfg)
    store.load_dataset(dataset, DEFAULT_REFERENCE_TIME)
    results = evaluate_operational(store, gt, cfg)
    return format_scorecard(results)


def run_agent_prompt(
    store: OntologyStore,
    llm: LLMClient,
    prompt: str,
    *,
    seed: int = DEFAULT_DEMO_SEED,
) -> AgentRunResult:
    """Seed `store` and execute `prompt` via `SupportAgent` + MCP tools."""
    dataset = generate_dataset(config=GeneratorConfig(seed=seed))
    store.load_dataset(dataset, DEFAULT_REFERENCE_TIME)
    agent = SupportAgent(llm=llm, tools=OntologyMcpTools(store))
    return agent.run(prompt)


def main(
    argv: Sequence[str] | None = None,
    *,
    out: TextIO | None = None,
    err: TextIO | None = None,
    environ: Mapping[str, str] | None = None,
    store_builder: Callable[[OperationalConfig], OntologyStore] = build_store,
    llm_builder: Callable[[OperationalConfig, LLMMode], LLMClient] | None = None,
) -> int:
    """CLI entrypoint for running Operational Memory demos from `.env`."""
    stdout = sys.stdout if out is None else out
    stderr = sys.stderr if err is None else err
    args = _build_parser().parse_args(argv)

    try:
        prompts = load_demo_prompts()
        env_path = Path(args.env) if args.env is not None else DEFAULT_ENV_FILE
        config = load_operational_config(
            env_path=env_path,
            require_env_file=args.env is not None,
            environ=environ,
            backend_override=args.backend,
        )
        if args.list or (
            not args.scorecard and args.case is None and args.prompt is None
        ):
            _print_catalog(stdout, config, prompts, args.llm)
            return 0

        if args.scorecard:
            store = store_builder(config)
            stdout.write(
                f"Backend: {config.store_backend} | Seed: {args.seed}\n\n"
            )
            stdout.write(run_scorecard(store, seed=args.seed) + "\n")
            return 0

        # Validate prompt and LLM setup before opening any remote store handle.
        selected_title, prompt_text = _resolve_prompt(
            prompts, case_id=args.case, custom_prompt=args.prompt
        )
        make_llm = (
            llm_builder if llm_builder is not None else _default_llm_builder
        )
        llm = make_llm(config, args.llm)
        store = store_builder(config)
        result = run_agent_prompt(store, llm, prompt_text, seed=args.seed)
        _print_agent_result(
            stdout,
            config=config,
            title=selected_title,
            prompt=prompt_text,
            result=result,
        )
        return 0
    except Exception as exc:
        stderr.write(f"Error: {exc}\n")
        return 1


def _default_llm_builder(config: OperationalConfig, mode: LLMMode) -> LLMClient:
    return build_llm_client(config, mode=mode)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_operational_demo",
        description="Run Operational Memory demos (Cosmos DB + MCP + SupportAgent).",
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--list",
        action="store_true",
        help="Show resolved .env config and all saved demo prompts.",
    )
    mode_group.add_argument(
        "--case",
        type=int,
        metavar="N",
        help="Run saved demo prompt #N from demo_prompts.json.",
    )
    mode_group.add_argument(
        "--prompt",
        type=str,
        help="Run a custom ad-hoc prompt through SupportAgent.",
    )
    mode_group.add_argument(
        "--scorecard",
        action="store_true",
        help="Run the 12-scenario benchmark evaluator and print a Markdown table.",
    )
    parser.add_argument(
        "--backend",
        choices=("local", "cosmos"),
        default=None,
        help="Override ONTOLOGY_STORE_BACKEND from .env.",
    )
    parser.add_argument(
        "--llm",
        choices=("auto", "gemini", "ollama"),
        default="auto",
        help="LLM mode: auto (Gemini->Ollama fallback), gemini, or ollama.",
    )
    parser.add_argument(
        "--env",
        default=None,
        help=f"Path to .env file (default: {DEFAULT_ENV_FILE} if present).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_DEMO_SEED,
        help=f"Synthetic dataset seed (default: {DEFAULT_DEMO_SEED}).",
    )
    return parser


def _resolve_prompt(
    prompts: Sequence[DemoPrompt],
    *,
    case_id: int | None,
    custom_prompt: str | None,
) -> tuple[str, str]:
    if custom_prompt is not None:
        require_non_empty(custom_prompt, "prompt")
        return "Custom Prompt", custom_prompt
    for item in prompts:
        if item.id == case_id:
            return f"Case {item.id} [{item.category}]: {item.title}", item.prompt
    valid_ids = ", ".join(str(p.id) for p in prompts)
    raise ValueError(f"Unknown --case {case_id}; available cases: {valid_ids}")


def _print_catalog(
    out: TextIO,
    config: OperationalConfig,
    prompts: Sequence[DemoPrompt],
    llm_mode: LLMMode,
) -> None:
    key_status = "configured" if config.gemini_api_key else "not set"
    store_detail = (
        config.cosmos_endpoint
        if config.store_backend == "cosmos"
        else "in-memory /pk mirror"
    )
    out.write(
        "Operational Memory Demo Configuration\n"
        f"  Store backend:  {config.store_backend} ({store_detail})\n"
        f"  LLM mode:       {llm_mode} "
        f"(Gemini key: {key_status}, model: {config.gemini_model}, "
        f"Ollama: {config.ollama_model})\n\n"
        "Saved Demo Cases (demo_prompts.json):\n"
    )
    for item in prompts:
        out.write(
            f"  [{item.id}] ({item.category}) {item.title} — {item.description}\n"
        )
    out.write(
        "\nExamples:\n"
        "  --case 1        Run saved case #1\n"
        "  --scorecard     Print 12-scenario benchmark table\n"
        '  --prompt "..."  Ask a custom question\n'
    )


def _print_agent_result(
    out: TextIO,
    *,
    config: OperationalConfig,
    title: str,
    prompt: str,
    result: AgentRunResult,
) -> None:
    tools_called = [trace.name for trace in result.tool_traces]
    out.write(f"=== {title} ===\n")
    out.write(f"Prompt:  {prompt}\n")
    out.write(f"Backend: {config.store_backend}\n\n")
    out.write("=== AGENT ANSWER ===\n")
    out.write(f"{result.answer}\n\n")
    out.write("=== TELEMETRY ===\n")
    out.write(f"Model:         {result.model}\n")
    out.write(f"Turns:         {result.turns}\n")
    out.write(
        f"Total Latency: {result.total_latency_ms:.0f} ms "
        f"(Store: {result.store_latency_ms:.2f} ms)\n"
    )
    out.write(f"Total RU:      {result.total_ru} RU\n")
    out.write(f"412 Conflicts: {result.conflict_count}\n")
    out.write(f"Tools Called:  {tools_called}\n")


if __name__ == "__main__":
    raise SystemExit(main())
