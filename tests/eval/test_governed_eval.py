"""Integration and fake-runner tests for the 12-scenario Governed evaluator."""

from collections.abc import Sequence
from typing import Any

from agent_memory.data.generator import DEFAULT_REFERENCE_TIME, generate_dataset
from agent_memory.data.ground_truth import GroundTruthConfig, compute_ground_truth
from agent_memory.eval.governed_eval import evaluate_governed
from agent_memory.eval.models import ScenarioStatus
from agent_memory.governed.protocol import QueryResult
from agent_memory.governed.sqlite_runner import SqliteGovernedRunner


class FakeGovernedRunner:
    """In-memory fake returning configured rows (or empty results) for any query."""

    def __init__(self, rows: tuple[tuple[Any, ...], ...] = ()) -> None:
        self._rows = rows
        self.queries: list[str] = []

    def query(self, sql: str, params: Sequence[Any] = ()) -> QueryResult:
        _ = params
        self.queries.append(sql)
        return QueryResult(columns=(), rows=self._rows, sql=sql)

    def list_tables(self) -> tuple[str, ...]:
        return ()


class TestEvaluateGoverned:
    def test_passes_all_read_scenarios_and_flags_live_writes_unsupported(self) -> None:
        dataset = generate_dataset()
        cfg = GroundTruthConfig(reference_time=DEFAULT_REFERENCE_TIME)
        gt = compute_ground_truth(dataset, cfg)

        with SqliteGovernedRunner() as runner:
            runner.load_dataset(dataset, DEFAULT_REFERENCE_TIME)
            results = evaluate_governed(runner, gt, cfg)

        expected_statuses = {
            1: ScenarioStatus.PASS,
            2: ScenarioStatus.PASS,
            3: ScenarioStatus.UNSUPPORTED,
            4: ScenarioStatus.UNSUPPORTED,
            5: ScenarioStatus.PASS,
            6: ScenarioStatus.PASS,
            7: ScenarioStatus.PASS,
            8: ScenarioStatus.PASS,
            9: ScenarioStatus.PASS,
            10: ScenarioStatus.PASS,
            11: ScenarioStatus.PASS,
            12: ScenarioStatus.PASS,
        }
        assert {r.scenario_id: r.status for r in results} == expected_statuses
        assert all(r.latency_ms >= 0.0 for r in results)

    def test_marks_all_read_scenarios_fail_on_empty_fake_runner(self) -> None:
        dataset = generate_dataset()
        cfg = GroundTruthConfig(reference_time=DEFAULT_REFERENCE_TIME)
        gt = compute_ground_truth(dataset, cfg)
        fake = FakeGovernedRunner(rows=())

        results = evaluate_governed(fake, gt, cfg)

        expected_statuses = {
            1: ScenarioStatus.FAIL,
            2: ScenarioStatus.FAIL,
            3: ScenarioStatus.UNSUPPORTED,
            4: ScenarioStatus.UNSUPPORTED,
            5: ScenarioStatus.FAIL,
            6: ScenarioStatus.FAIL,
            7: ScenarioStatus.FAIL,
            8: ScenarioStatus.FAIL,
            9: ScenarioStatus.FAIL,
            10: ScenarioStatus.FAIL,
            11: ScenarioStatus.FAIL,
            12: ScenarioStatus.FAIL,
        }
        assert {r.scenario_id: r.status for r in results} == expected_statuses
        # Read scenarios issue queries; S3/S4 stay UNSUPPORTED without touching runner.
        assert all(
            r.notes == "Mismatch vs ground truth"
            for r in results
            if r.status is ScenarioStatus.FAIL
        )
        assert not any("MITIGATED" in q or "UPDATE" in q for q in fake.queries)

    def test_detects_duplicate_rows_instead_of_collapsing_in_dict(self) -> None:
        dataset = generate_dataset()
        cfg = GroundTruthConfig(reference_time=DEFAULT_REFERENCE_TIME)
        gt = compute_ground_truth(dataset, cfg)
        all_rows = tuple((k.value, v) for k, v in gt.mttr_by_criticality_30d.items())
        # Include every valid row plus one duplicate so plain dict() would pass.
        fake = FakeGovernedRunner(rows=(*all_rows, all_rows[0]))

        results = evaluate_governed(fake, gt, cfg)
        by_id = {r.scenario_id: r for r in results}

        assert by_id[9].status is ScenarioStatus.FAIL
