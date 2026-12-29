"""Integration and fake-store tests for the 12-scenario Operational evaluator."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta

import pytest
from helpers import BASE_TIME, make_empty_dataset, make_mini_dataset

from agent_memory.data.generator import DEFAULT_REFERENCE_TIME, generate_dataset
from agent_memory.data.ground_truth import GroundTruthConfig, compute_ground_truth
from agent_memory.data.models import Incident, IncidentSeverity, IncidentStatus
from agent_memory.eval import (
    ScenarioStatus,
    evaluate_governed,
    evaluate_operational,
    format_scorecard,
)
from agent_memory.governed.sqlite_runner import SqliteGovernedRunner
from agent_memory.operational.store import (
    IncidentContext,
    IncidentRecord,
    LocalCosmosStore,
    OperationMetrics,
)


class _BrokenConcurrencyStore(LocalCosmosStore):
    """Fake store that ignores stale _etag checks to verify S4 detects missing 412."""

    def update_incident_status(
        self,
        incident_id: str,
        new_status: IncidentStatus,
        etag: str,
        *,
        resolved_at: datetime | None = None,
    ) -> tuple[IncidentRecord, OperationMetrics]:
        _ = etag
        current_etag = self.get_incident_context(incident_id).etag
        return super().update_incident_status(
            incident_id, new_status, current_etag, resolved_at=resolved_at
        )


class _CrossPartitionContextStore(LocalCosmosStore):
    """Fake store marking get_incident_context as cross-partition to test S1 guard."""

    def get_incident_context(
        self, incident_id: str, *, as_of: datetime | None = None
    ) -> IncidentContext:
        ctx = super().get_incident_context(incident_id, as_of=as_of)
        return replace(ctx, metrics=replace(ctx.metrics, cross_partition=True))


class _DuplicateActiveListingStore(LocalCosmosStore):
    """Fake store returning a duplicate active incident row to test S2 guard."""

    def list_active_incidents(
        self,
    ) -> tuple[tuple[IncidentRecord, ...], OperationMetrics]:
        records, metrics = super().list_active_incidents()
        return (*records, records[0]), metrics


class _StaticEtagStore(LocalCosmosStore):
    """Fake store returning a constant _etag on reads/writes to test S3 rotation."""

    _STATIC_ETAG = '"static"'

    def get_incident_context(
        self, incident_id: str, *, as_of: datetime | None = None
    ) -> IncidentContext:
        ctx = super().get_incident_context(incident_id, as_of=as_of)
        return replace(ctx, etag=self._STATIC_ETAG)

    def update_incident_status(
        self,
        incident_id: str,
        new_status: IncidentStatus,
        etag: str,
        *,
        resolved_at: datetime | None = None,
    ) -> tuple[IncidentRecord, OperationMetrics]:
        _ = etag
        real_etag = super().get_incident_context(incident_id).etag
        record, metrics = super().update_incident_status(
            incident_id, new_status, real_etag, resolved_at=resolved_at
        )
        return replace(record, etag=self._STATIC_ETAG), metrics


class TestEvaluateOperational:
    def test_passes_operational_and_multihop_and_flags_analytics_unsupported(
        self,
    ) -> None:
        dataset = generate_dataset()
        cfg = GroundTruthConfig(reference_time=DEFAULT_REFERENCE_TIME)
        gt = compute_ground_truth(dataset, cfg)
        store = LocalCosmosStore()
        store.load_dataset(dataset, DEFAULT_REFERENCE_TIME)

        results = evaluate_operational(store, gt, cfg)

        expected = {
            1: ScenarioStatus.PASS,
            2: ScenarioStatus.PASS,
            3: ScenarioStatus.PASS,
            4: ScenarioStatus.PASS,
            5: ScenarioStatus.PASS,
            6: ScenarioStatus.PASS,
            7: ScenarioStatus.PASS,
            8: ScenarioStatus.PASS,
            9: ScenarioStatus.UNSUPPORTED,
            10: ScenarioStatus.UNSUPPORTED,
            11: ScenarioStatus.UNSUPPORTED,
            12: ScenarioStatus.UNSUPPORTED,
        }
        assert {r.scenario_id: r.status for r in results} == expected
        assert all(r.latency_ms >= 0.0 for r in results)
        assert all(
            "RU)" in r.notes for r in results if r.status is ScenarioStatus.PASS
        )
        scorecard = format_scorecard(results)
        assert "| 4 | A | Concurrent update conflict (412) | PASS |" in scorecard
        assert "| 9 | C | 30-day MTTR by criticality | UNSUPPORTED |" in scorecard

    def test_passes_when_mitigate_and_concurrency_target_same_incident(self) -> None:
        dataset = make_mini_dataset()
        cfg = GroundTruthConfig(
            reference_time=BASE_TIME,
            core_service_id="svc-core",
            failing_service_id="svc-edge",
            failure_mode="Mode A",
        )
        gt = compute_ground_truth(dataset, cfg)
        assert gt.mitigate_incident_id == gt.concurrency_incident_id

        store = LocalCosmosStore()
        store.load_dataset(dataset, BASE_TIME)
        results = evaluate_operational(store, gt, cfg)

        assert all(r.status is ScenarioStatus.PASS for r in results[:8])
        assert all(r.status is ScenarioStatus.UNSUPPORTED for r in results[8:])

    def test_passes_with_distinct_open_and_investigating_incidents_for_s3_and_s4(
        self,
    ) -> None:
        base = make_mini_dataset()
        older_investigating_p1 = Incident(
            "inc-p1-inv",
            "svc-core",
            IncidentSeverity.P1,
            IncidentStatus.INVESTIGATING,
            BASE_TIME - timedelta(minutes=25),
            None,
            "Mode A",
            "rb-core",
        )
        dataset = make_mini_dataset(
            incidents=(*base.incidents, older_investigating_p1)
        )
        cfg = GroundTruthConfig(
            reference_time=BASE_TIME,
            core_service_id="svc-core",
            failing_service_id="svc-edge",
            failure_mode="Mode A",
        )
        gt = compute_ground_truth(dataset, cfg)
        assert gt.mitigate_incident_id == "inc-breach"
        assert gt.concurrency_incident_id == "inc-p1-inv"

        store = LocalCosmosStore()
        store.load_dataset(dataset, BASE_TIME)
        results = evaluate_operational(store, gt, cfg)

        assert all(r.status is ScenarioStatus.PASS for r in results[:8])

    @pytest.mark.parametrize(
        ("core_service_id", "failing_service_id", "failure_mode"),
        [
            ("svc-leaf", "svc-edge", "Mode A"),
            ("svc-core", "svc-core", "Mode A"),
            ("svc-core", "svc-edge", "Unseen Failure Mode"),
        ],
    )
    def test_handles_custom_configs_with_empty_graph_or_outcome_matches(
        self,
        core_service_id: str,
        failing_service_id: str,
        failure_mode: str,
    ) -> None:
        dataset = make_mini_dataset()
        cfg = GroundTruthConfig(
            reference_time=BASE_TIME,
            core_service_id=core_service_id,
            failing_service_id=failing_service_id,
            failure_mode=failure_mode,
        )
        gt = compute_ground_truth(dataset, cfg)
        store = LocalCosmosStore()
        store.load_dataset(dataset, BASE_TIME)

        results = evaluate_operational(store, gt, cfg)

        assert all(r.status is ScenarioStatus.PASS for r in results[:8])

    def test_honors_shifted_config_reference_time_independent_of_store_clock(
        self,
    ) -> None:
        dataset = make_mini_dataset()
        # Shift evaluation clock +15m so inc-approach (20m -> 35m vs 30m SLA) breaches.
        shifted_time = BASE_TIME + timedelta(minutes=15)
        cfg = GroundTruthConfig(
            reference_time=shifted_time,
            core_service_id="svc-core",
            failing_service_id="svc-edge",
            failure_mode="Mode A",
        )
        gt = compute_ground_truth(dataset, cfg)
        store = LocalCosmosStore()
        store.load_dataset(dataset, BASE_TIME)

        results = evaluate_operational(store, gt, cfg)

        assert all(r.status is ScenarioStatus.PASS for r in results[:8])

    def test_marks_s1_through_s8_fail_on_empty_store_without_crashing(self) -> None:
        dataset = generate_dataset()
        cfg = GroundTruthConfig(reference_time=DEFAULT_REFERENCE_TIME)
        gt = compute_ground_truth(dataset, cfg)
        empty_store = LocalCosmosStore()
        empty_store.load_dataset(make_empty_dataset(), DEFAULT_REFERENCE_TIME)

        results = evaluate_operational(empty_store, gt, cfg)

        assert all(r.status is ScenarioStatus.FAIL for r in results[:8])
        assert all(r.status is ScenarioStatus.UNSUPPORTED for r in results[8:])

    def test_scenario_1_fails_if_incident_context_scans_cross_partition(self) -> None:
        dataset = generate_dataset()
        cfg = GroundTruthConfig(reference_time=DEFAULT_REFERENCE_TIME)
        gt = compute_ground_truth(dataset, cfg)
        store = _CrossPartitionContextStore()
        store.load_dataset(dataset, DEFAULT_REFERENCE_TIME)

        by_id = {r.scenario_id: r for r in evaluate_operational(store, gt, cfg)}

        assert by_id[1].status is ScenarioStatus.FAIL
        assert "cross_partition=True" in by_id[1].notes

    def test_scenario_2_fails_when_active_listing_contains_duplicate_ids(self) -> None:
        dataset = make_mini_dataset()
        cfg = GroundTruthConfig(
            reference_time=BASE_TIME,
            core_service_id="svc-core",
            failing_service_id="svc-edge",
            failure_mode="Mode A",
        )
        gt = compute_ground_truth(dataset, cfg)
        store = _DuplicateActiveListingStore()
        store.load_dataset(dataset, BASE_TIME)

        by_id = {r.scenario_id: r for r in evaluate_operational(store, gt, cfg)}

        assert by_id[2].status is ScenarioStatus.FAIL

    def test_scenario_3_fails_when_target_incident_is_not_initially_open(self) -> None:
        dataset = make_mini_dataset()
        cfg = GroundTruthConfig(
            reference_time=BASE_TIME,
            core_service_id="svc-core",
            failing_service_id="svc-edge",
            failure_mode="Mode A",
        )
        gt = compute_ground_truth(dataset, cfg)
        store = LocalCosmosStore()
        store.load_dataset(dataset, BASE_TIME)
        etag = store.get_incident_context(gt.mitigate_incident_id).etag
        store.update_incident_status(
            gt.mitigate_incident_id, IncidentStatus.MITIGATED, etag
        )

        by_id = {r.scenario_id: r for r in evaluate_operational(store, gt, cfg)}

        assert by_id[3].status is ScenarioStatus.FAIL
        assert "OPEN precondition" in by_id[3].notes

    def test_scenario_3_fails_when_backend_does_not_rotate_etag(self) -> None:
        dataset = make_mini_dataset()
        cfg = GroundTruthConfig(
            reference_time=BASE_TIME,
            core_service_id="svc-core",
            failing_service_id="svc-edge",
            failure_mode="Mode A",
        )
        gt = compute_ground_truth(dataset, cfg)
        store = _StaticEtagStore()
        store.load_dataset(dataset, BASE_TIME)

        by_id = {r.scenario_id: r for r in evaluate_operational(store, gt, cfg)}

        assert by_id[3].status is ScenarioStatus.FAIL
        assert "etag_rotated=False" in by_id[3].notes

    def test_scenario_4_fails_when_backend_skips_etag_conflict_check(self) -> None:
        dataset = generate_dataset()
        cfg = GroundTruthConfig(reference_time=DEFAULT_REFERENCE_TIME)
        gt = compute_ground_truth(dataset, cfg)
        store = _BrokenConcurrencyStore()
        store.load_dataset(dataset, DEFAULT_REFERENCE_TIME)

        by_id = {r.scenario_id: r for r in evaluate_operational(store, gt, cfg)}

        assert by_id[3].status is ScenarioStatus.PASS
        assert by_id[4].status is ScenarioStatus.FAIL
        assert "conflict status=ok" in by_id[4].notes

    def test_operational_and_governed_complement_each_other_across_all_12_scenarios(
        self,
    ) -> None:
        dataset = generate_dataset()
        cfg = GroundTruthConfig(reference_time=DEFAULT_REFERENCE_TIME)
        gt = compute_ground_truth(dataset, cfg)

        ops_store = LocalCosmosStore()
        ops_store.load_dataset(dataset, DEFAULT_REFERENCE_TIME)
        ops_by_id = {
            r.scenario_id: r.status
            for r in evaluate_operational(ops_store, gt, cfg)
        }

        with SqliteGovernedRunner() as gov_runner:
            gov_runner.load_dataset(dataset, DEFAULT_REFERENCE_TIME)
            gov_by_id = {
                r.scenario_id: r.status
                for r in evaluate_governed(gov_runner, gt, cfg)
            }

        assert {
            sid
            for sid in range(1, 13)
            if ScenarioStatus.PASS in (ops_by_id[sid], gov_by_id[sid])
        } == set(range(1, 13))
