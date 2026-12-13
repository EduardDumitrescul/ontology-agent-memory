"""Behavior-matrix unit tests for the data-driven ontology dataset generator."""

from datetime import datetime

import pytest

from agent_memory.data.generator import GeneratorConfig, generate_dataset
from agent_memory.data.models import (
    SLA,
    ActionType,
    Customer,
    CustomerTier,
    IncidentSeverity,
    IncidentStatus,
    Service,
    ServiceCriticality,
    Subscription,
)
from agent_memory.data.seed_catalog import FailureMode, SeedCatalog


def make_catalog(**overrides: object) -> SeedCatalog:
    defaults: dict[str, object] = {
        "slas": (SLA("sla-1", CustomerTier.ENTERPRISE, 15, 60, "#ops"),),
        "customers": (Customer("c-1", "Demo Co", CustomerTier.ENTERPRISE, "us-east"),),
        "services": (
            Service(
                "custom-svc", "Custom API", ServiceCriticality.TIER_0, "core", "sla-1"
            ),
        ),
        "subscriptions": (Subscription("c-1", "custom-svc"),),
        "service_dependencies": (),
        "failure_modes": (FailureMode("Disk full", "ENOSPC errors", "1. Free disk"),),
        "novel_root_causes": ("Unseen kernel panic",),
    }
    defaults.update(overrides)
    return SeedCatalog(**defaults)  # type: ignore[arg-type]


class TestGeneratorConfig:
    @pytest.mark.parametrize(
        "kwargs",
        [
            {"reference_time": datetime(2026, 12, 1, 12, 0)},
            {"active_p1_count": -1},
            {"active_p2_count": -1},
            {"uncovered_tier0_count": -1},
            {"incident_count": 4},
            {"historical_window_days": 2},
            {"min_actions_per_incident": 0},
            {"min_actions_per_incident": 3, "max_actions_per_incident": 2},
            {"runbooks_per_criticality": ((ServiceCriticality.TIER_0, 0),)},
            {"runbooks_per_criticality": ((ServiceCriticality.TIER_0, -1),)},
            {
                "runbooks_per_criticality": (
                    (ServiceCriticality.TIER_0, 1),
                    (ServiceCriticality.TIER_0, 2),
                )
            },
        ],
    )
    def test_rejects_invalid_config_values(self, kwargs: dict[str, object]) -> None:
        with pytest.raises(ValueError):
            GeneratorConfig(**kwargs)  # type: ignore[arg-type]


class TestGenerateDataset:
    def test_matches_default_benchmark_counts_and_action_types(self) -> None:
        dataset = generate_dataset()

        assert len(dataset.customers) == 15
        assert len(dataset.services) == 12
        assert len(dataset.slas) == 3
        assert len(dataset.runbooks) == 20
        assert len(dataset.incidents) == 60
        assert 60 <= len(dataset.agent_actions) <= 180
        assert {a.action_type for a in dataset.agent_actions} == {
            ActionType.DIAGNOSE,
            ActionType.MITIGATE,
            ActionType.ESCALATE,
            ActionType.NOTE,
        }

    def test_is_deterministic_for_same_seed(self) -> None:
        first = generate_dataset(config=GeneratorConfig(seed=42))
        second = generate_dataset(config=GeneratorConfig(seed=42))
        assert first == second

    def test_varies_across_different_seeds(self) -> None:
        first = generate_dataset(config=GeneratorConfig(seed=42))
        different = generate_dataset(config=GeneratorConfig(seed=99))
        assert first.incidents != different.incidents

    @pytest.mark.parametrize("incident_count", [5, 100])
    def test_supports_configurable_incident_count(self, incident_count: int) -> None:
        cfg = GeneratorConfig(
            incident_count=incident_count,
            min_actions_per_incident=2,
            max_actions_per_incident=2,
        )
        dataset = generate_dataset(config=cfg)

        assert len(dataset.incidents) == incident_count
        assert len(dataset.agent_actions) == incident_count * 2

    def test_supports_zero_incidents_and_single_action_boundary(self) -> None:
        cfg = GeneratorConfig(
            incident_count=0,
            active_p1_count=0,
            active_p2_count=0,
            uncovered_tier0_count=0,
            historical_window_days=3,
            min_actions_per_incident=1,
            max_actions_per_incident=1,
        )
        dataset = generate_dataset(config=cfg)

        assert dataset.incidents == ()
        assert dataset.agent_actions == ()

    def test_supports_custom_runbooks_per_criticality(self) -> None:
        cfg = GeneratorConfig(
            runbooks_per_criticality=(
                (ServiceCriticality.TIER_0, 3),
                (ServiceCriticality.TIER_1, 1),
                (ServiceCriticality.TIER_2, 1),
            )
        )
        dataset = generate_dataset(config=cfg)

        assert len(dataset.runbooks) == (4 * 3) + (4 * 1) + (4 * 1)

    @pytest.mark.parametrize(
        ("catalog_overrides", "match"),
        [
            ({"services": ()}, "at least one service"),
            ({"failure_modes": ()}, "at least one failure mode"),
            ({"novel_root_causes": ()}, "novel_root_causes"),
        ],
    )
    def test_rejects_empty_catalog_collections(
        self,
        catalog_overrides: dict[str, object],
        match: str,
    ) -> None:
        bad_catalog = make_catalog(**catalog_overrides)
        with pytest.raises(ValueError, match=match):
            generate_dataset(catalog=bad_catalog)

    def test_generates_unique_ids_and_valid_service_runbook_links(self) -> None:
        dataset = generate_dataset()
        runbook_service = {r.runbook_id: r.service_id for r in dataset.runbooks}

        assert len({r.runbook_id for r in dataset.runbooks}) == len(dataset.runbooks)
        assert len({i.incident_id for i in dataset.incidents}) == len(dataset.incidents)
        assert len({a.action_id for a in dataset.agent_actions}) == len(
            dataset.agent_actions
        )
        assert all(
            inc.runbook_id is None or runbook_service[inc.runbook_id] == inc.service_id
            for inc in dataset.incidents
        )

    def test_seeds_active_p1_and_p2_incidents(self) -> None:
        dataset = generate_dataset()
        active_p1s = [
            inc
            for inc in dataset.incidents
            if inc.severity is IncidentSeverity.P1 and inc.resolved_at is None
        ]
        active_p2s = [
            inc
            for inc in dataset.incidents
            if inc.severity is IncidentSeverity.P2 and inc.resolved_at is None
        ]

        assert len(active_p1s) == 2
        assert len(active_p2s) == 1

    def test_seeds_two_uncovered_tier0_services_that_escalate(self) -> None:
        cfg = GeneratorConfig(min_actions_per_incident=2, max_actions_per_incident=2)
        dataset = generate_dataset(config=cfg)
        tier0_ids = {
            s.service_id
            for s in dataset.services
            if s.criticality is ServiceCriticality.TIER_0
        }
        uncovered = [
            inc
            for inc in dataset.incidents
            if inc.service_id in tier0_ids and inc.runbook_id is None
        ]
        actions_by_inc: dict[str, list[ActionType]] = {}
        for act in dataset.agent_actions:
            actions_by_inc.setdefault(act.incident_id, []).append(act.action_type)

        assert len({inc.service_id for inc in uncovered}) == 2
        assert all(
            actions_by_inc[inc.incident_id][1] is ActionType.ESCALATE
            for inc in uncovered
        )

    def test_enforces_incident_and_action_timestamp_invariants(self) -> None:
        cfg = GeneratorConfig(incident_count=60, active_p1_count=5)
        dataset = generate_dataset(config=cfg)
        incidents_by_id = {i.incident_id: i for i in dataset.incidents}

        active_p1_opens = [
            inc.opened_at
            for inc in dataset.incidents
            if inc.severity is IncidentSeverity.P1 and inc.resolved_at is None
        ]
        assert len(set(active_p1_opens)) == 5
        assert all(inc.opened_at <= cfg.reference_time for inc in dataset.incidents)
        assert all(
            inc.resolved_at <= cfg.reference_time
            for inc in dataset.incidents
            if inc.status is IncidentStatus.RESOLVED and inc.resolved_at is not None
        )

        last_time_by_inc: dict[str, datetime] = {}
        for act in dataset.agent_actions:
            inc = incidents_by_id[act.incident_id]
            upper = inc.resolved_at or cfg.reference_time
            assert inc.opened_at <= act.executed_at <= upper
            if inc.incident_id in last_time_by_inc:
                assert act.executed_at >= last_time_by_inc[inc.incident_id]
            last_time_by_inc[inc.incident_id] = act.executed_at

    def test_p1_resolution_duration_stays_within_criticality_ceiling(self) -> None:
        cfg = GeneratorConfig(incident_count=200)
        dataset = generate_dataset(config=cfg)
        svc_crit = {s.service_id: s.criticality for s in dataset.services}

        for inc in dataset.incidents:
            if (
                inc.severity is IncidentSeverity.P1
                and inc.resolved_at is not None
                and svc_crit[inc.service_id] is ServiceCriticality.TIER_0
            ):
                duration_min = (inc.resolved_at - inc.opened_at).total_seconds() / 60
                assert duration_min <= 95

    def test_works_with_custom_minimal_catalog(self) -> None:
        cfg = GeneratorConfig(
            incident_count=6,
            active_p1_count=1,
            active_p2_count=1,
            uncovered_tier0_count=1,
        )
        dataset = generate_dataset(catalog=make_catalog(), config=cfg)

        assert len(dataset.incidents) == 6
        assert all(inc.service_id == "custom-svc" for inc in dataset.incidents)
