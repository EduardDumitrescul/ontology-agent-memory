"""Behavior-matrix unit tests for evaluation result models and scorecard."""

import pytest

from agent_memory.eval.models import (
    ScenarioEvaluation,
    ScenarioStatus,
    format_scorecard,
)


def make_evaluation(**overrides: object) -> ScenarioEvaluation:
    defaults: dict[str, object] = {
        "scenario_id": 1,
        "category": "A",
        "title": "Active P1 context lookup",
        "status": ScenarioStatus.PASS,
        "latency_ms": 1.25,
        "notes": "Matched ground truth",
    }
    defaults.update(overrides)
    return ScenarioEvaluation(**defaults)  # type: ignore[arg-type]


class TestScenarioEvaluation:
    def test_constructs_valid_evaluation(self) -> None:
        ev = make_evaluation()
        assert ev.scenario_id == 1
        assert ev.status is ScenarioStatus.PASS

    @pytest.mark.parametrize("bad_id", [0, -1, 13])
    def test_rejects_out_of_range_scenario_id(self, bad_id: int) -> None:
        with pytest.raises(ValueError, match="scenario_id"):
            make_evaluation(scenario_id=bad_id)

    @pytest.mark.parametrize("field", ["category", "title"])
    @pytest.mark.parametrize("bad_value", ["", "   "])
    def test_rejects_empty_text_fields(self, field: str, bad_value: str) -> None:
        with pytest.raises(ValueError, match=field):
            make_evaluation(**{field: bad_value})

    def test_rejects_negative_latency(self) -> None:
        with pytest.raises(ValueError, match="latency_ms"):
            make_evaluation(latency_ms=-0.1)


class TestFormatScorecard:
    def test_formats_header_and_rows(self) -> None:
        table = format_scorecard(
            [
                make_evaluation(scenario_id=1, status=ScenarioStatus.PASS),
                make_evaluation(
                    scenario_id=3,
                    status=ScenarioStatus.UNSUPPORTED,
                    latency_ms=0.0,
                    notes="Read-only lakehouse",
                ),
            ]
        )
        lines = table.splitlines()
        assert len(lines) == 4
        assert "| 1 | A | Active P1 context lookup | PASS | 1.25 |" in lines[2]
        assert "| 3 | A | Active P1 context lookup | UNSUPPORTED | 0.00 |" in lines[3]

    def test_formats_empty_results_with_header_only(self) -> None:
        lines = format_scorecard([]).splitlines()
        assert len(lines) == 2
