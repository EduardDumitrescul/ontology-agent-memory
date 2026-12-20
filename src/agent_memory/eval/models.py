"""Immutable evaluation result types and Markdown scorecard formatter."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

MIN_SCENARIO_ID = 1
MAX_SCENARIO_ID = 12


class ScenarioStatus(StrEnum):
    """Outcome classification for a single benchmark scenario evaluation."""

    PASS = "PASS"
    PARTIAL = "PARTIAL"
    FAIL = "FAIL"
    UNSUPPORTED = "UNSUPPORTED"


@dataclass(frozen=True, slots=True)
class ScenarioEvaluation:
    """Measured outcome of running one benchmark scenario on a memory stack."""

    scenario_id: int
    category: str
    title: str
    status: ScenarioStatus
    latency_ms: float
    notes: str = ""

    def __post_init__(self) -> None:
        if not MIN_SCENARIO_ID <= self.scenario_id <= MAX_SCENARIO_ID:
            raise ValueError(
                f"scenario_id must be between {MIN_SCENARIO_ID} and {MAX_SCENARIO_ID}"
            )
        if not self.category.strip():
            raise ValueError("category must be non-empty")
        if not self.title.strip():
            raise ValueError("title must be non-empty")
        if self.latency_ms < 0:
            raise ValueError("latency_ms must be non-negative")


def format_scorecard(results: Sequence[ScenarioEvaluation]) -> str:
    """Render scenario evaluations as a concise Markdown comparison table."""
    lines = [
        "| # | Category | Scenario | Status | Latency (ms) | Notes |",
        "| :---: | :---: | :--- | :---: | :---: | :--- |",
    ]
    for r in results:
        lines.append(
            f"| {r.scenario_id} | {r.category} | {r.title} | "
            f"{r.status.value} | {r.latency_ms:.2f} | {r.notes} |"
        )
    return "\n".join(lines)
