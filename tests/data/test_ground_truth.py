"""Behavior-matrix unit tests for benchmark ground-truth calculations."""

from datetime import UTC, datetime, timedelta

import pytest

from agent_memory.data.generator import DEFAULT_REFERENCE_TIME, generate_dataset
from agent_memory.data.ground_truth import (
    CONFLICT_HTTP_STATUS,
    GroundTruthConfig,
    SlaResponseState,
    compute_ground_truth,
)
from agent_memory.data.models import (
    SLA,
    ActionType,
    AgentAction,
    Customer,
    CustomerTier,
    Incident,
    IncidentSeverity,
    IncidentStatus,
    OntologyDataset,
    Runbook,
    Service,
    ServiceCriticality,
    ServiceDependency,
    Subscription,
)

BASE_TIME = datetime(2026, 12, 1, 12, 0, 0, tzinfo=UTC)


def make_mini_dataset(**overrides: object) -> OntologyDataset:
    """Small deterministic dataset with hand-verifiable answers for every scenario."""
    defaults: dict[str, object] = {
        "customers": (
            Customer("c-ent", "Ent Co", CustomerTier.ENTERPRISE, "eu-west"),
            Customer("c-std", "Std Co", CustomerTier.STANDARD, "us-east"),
        ),
        "slas": (
            SLA("sla-ent", CustomerTier.ENTERPRISE, 10, 60, "#ent"),
            SLA("sla-std", CustomerTier.STANDARD, 30, 120, "#std"),
        ),
        "services": (
            Service("svc-core", "Core", ServiceCriticality.TIER_0, "team-a", "sla-ent"),
            Service("svc-mid", "Mid", ServiceCriticality.TIER_0, "team-b", "sla-ent"),
            Service("svc-edge", "Edge", ServiceCriticality.TIER_1, "team-c", "sla-std"),
            Service("svc-leaf", "Leaf", ServiceCriticality.TIER_2, "team-d", "sla-std"),
        ),
        "subscriptions": (
            Subscription("c-ent", "svc-core"),
            Subscription("c-ent", "svc-mid"),
            Subscription("c-std", "svc-edge"),
        ),
        "service_dependencies": (
            ServiceDependency("svc-mid", "svc-core"),
            ServiceDependency("svc-edge", "svc-mid"),
        ),
        "runbooks": (
            Runbook("rb-core", "svc-core", "Core RB", "503", "1. Restart", "1.0"),
            Runbook("rb-mid", "svc-mid", "Mid RB", "502", "1. Reload", "1.0"),
            Runbook("rb-edge", "svc-edge", "Edge RB", "504", "1. Flush", "1.0"),
        ),
        "incidents": (
            # Active P1: 12m elapsed vs 10m target -> BREACHED
            Incident(
                "inc-breach",
                "svc-core",
                IncidentSeverity.P1,
                IncidentStatus.OPEN,
                BASE_TIME - timedelta(minutes=12),
                None,
                "Mode A",
                "rb-core",
            ),
            # Active P2: 20m elapsed vs 30m target (66.7%) -> APPROACHING
            Incident(
                "inc-approach",
                "svc-edge",
                IncidentSeverity.P2,
                IncidentStatus.INVESTIGATING,
                BASE_TIME - timedelta(minutes=20),
                None,
                "Mode B",
                None,
            ),
            # Resolved P1 on svc-core (40m <= 60m SLA)
            Incident(
                "inc-hist-core",
                "svc-core",
                IncidentSeverity.P1,
                IncidentStatus.RESOLVED,
                BASE_TIME - timedelta(days=5),
                BASE_TIME - timedelta(days=5) + timedelta(minutes=40),
                "Mode A",
                "rb-core",
            ),
            # Older uncovered P1 on svc-core (ignored because inc-hist-core is newer)
            Incident(
                "inc-old-core-uncovered",
                "svc-core",
                IncidentSeverity.P1,
                IncidentStatus.RESOLVED,
                BASE_TIME - timedelta(days=20),
                BASE_TIME - timedelta(days=20) + timedelta(minutes=50),
                "Old Novel",
                None,
            ),
            # Latest P1 on svc-mid is uncovered (90m > 60m Enterprise SLA -> breached)
            Incident(
                "inc-hist-mid",
                "svc-mid",
                IncidentSeverity.P1,
                IncidentStatus.RESOLVED,
                BASE_TIME - timedelta(days=2),
                BASE_TIME - timedelta(days=2) + timedelta(minutes=90),
                "Novel X",
                None,
            ),
            # Resolved P1 on svc-edge itself (must be excluded from upstream runbooks)
            Incident(
                "inc-old-edge",
                "svc-edge",
                IncidentSeverity.P1,
                IncidentStatus.RESOLVED,
                BASE_TIME - timedelta(days=45),
                BASE_TIME - timedelta(days=45) + timedelta(minutes=60),
                "Mode B",
                "rb-edge",
            ),
            # 4th service P1 to exercise top-3 truncation
            Incident(
                "inc-leaf",
                "svc-leaf",
                IncidentSeverity.P1,
                IncidentStatus.RESOLVED,
                BASE_TIME - timedelta(days=10),
                BASE_TIME - timedelta(days=10) + timedelta(minutes=30),
                "Mode C",
                None,
            ),
        ),
        "agent_actions": (
            AgentAction(
                "a-1",
                "inc-hist-core",
                "ag-1",
                ActionType.MITIGATE,
                "Ran rb-core",
                "SUCCESS",
                BASE_TIME - timedelta(days=5),
            ),
            # Action on OPEN incident must not count as a "past" resolved outcome
            AgentAction(
                "a-2",
                "inc-breach",
                "ag-1",
                ActionType.ESCALATE,
                "Paged team-a",
                "ESCALATED",
                BASE_TIME - timedelta(minutes=5),
            ),
            # Outside 90-day escalation window
            AgentAction(
                "a-old",
                "inc-old-edge",
                "ag-1",
                ActionType.ESCALATE,
                "Old page",
                "ESCALATED",
                BASE_TIME - timedelta(days=95),
            ),
        ),
    }
    defaults.update(overrides)
    return OntologyDataset(**defaults)  # type: ignore[arg-type]


def make_config(**overrides: object) -> GroundTruthConfig:
    defaults: dict[str, object] = {
        "reference_time": BASE_TIME,
        "core_service_id": "svc-core",
        "failing_service_id": "svc-edge",
        "failure_mode": "Mode A",
    }
    defaults.update(overrides)
    return GroundTruthConfig(**defaults)  # type: ignore[arg-type]


class TestGroundTruthConfig:
    def test_rejects_naive_reference_time(self) -> None:
        with pytest.raises(ValueError, match="timezone-aware"):
            GroundTruthConfig(reference_time=datetime(2026, 12, 1, 12, 0))

    @pytest.mark.parametrize(
        "field",
        ["core_service_id", "failing_service_id", "failure_mode"],
    )
    @pytest.mark.parametrize("bad_value", ["", "   "])
    def test_rejects_empty_string_fields(self, field: str, bad_value: str) -> None:
        kwargs: dict[str, object] = {"reference_time": BASE_TIME, field: bad_value}
        with pytest.raises(ValueError, match=field):
            GroundTruthConfig(**kwargs)  # type: ignore[arg-type]


class TestComputeGroundTruth:
    def test_active_p1_context_includes_direct_subscribers(self) -> None:
        gt = compute_ground_truth(make_mini_dataset(), make_config())

        assert gt.active_p1_context.incident_id == "inc-breach"
        assert gt.active_p1_context.sla_id == "sla-ent"
        assert gt.active_p1_context.impacted_customer_ids == ("c-ent",)
        assert gt.mitigate_incident_id == "inc-breach"
        assert gt.concurrency_incident_id == "inc-breach"
        assert gt.expected_conflict_status == CONFLICT_HTTP_STATUS

    @pytest.mark.parametrize(
        ("elapsed_min", "expected_state"),
        [
            (5, SlaResponseState.WITHIN_TARGET),
            (6, SlaResponseState.APPROACHING),
            (10, SlaResponseState.APPROACHING),
            (11, SlaResponseState.BREACHED),
        ],
    )
    def test_sla_response_state_boundaries(
        self, elapsed_min: int, expected_state: SlaResponseState
    ) -> None:
        ds = make_mini_dataset(
            incidents=(
                Incident(
                    "inc-1",
                    "svc-core",
                    IncidentSeverity.P1,
                    IncidentStatus.OPEN,
                    BASE_TIME - timedelta(minutes=elapsed_min),
                    None,
                    "Mode A",
                    "rb-core",
                ),
            ),
            agent_actions=(),
        )
        gt = compute_ground_truth(ds, make_config())
        assert gt.sla_response_states == {"inc-1": expected_state}

    def test_multihop_downstream_impact_and_upstream_runbooks_exclude_self(
        self,
    ) -> None:
        gt = compute_ground_truth(make_mini_dataset(), make_config())

        assert gt.downstream_service_ids == ("svc-edge", "svc-mid")
        assert gt.impacted_enterprise_customer_ids == ("c-ent",)
        assert gt.upstream_resolved_runbook_ids == ("rb-core",)

    def test_bfs_handles_dependency_cycles_without_looping(self) -> None:
        cyclic_deps = (
            ServiceDependency("svc-mid", "svc-core"),
            ServiceDependency("svc-core", "svc-mid"),
        )
        gt = compute_ground_truth(
            make_mini_dataset(service_dependencies=cyclic_deps), make_config()
        )
        assert gt.downstream_service_ids == ("svc-mid",)

    def test_action_outcomes_count_only_resolved_incidents(self) -> None:
        gt = compute_ground_truth(make_mini_dataset(), make_config())
        assert gt.failure_mode_action_outcomes == {"SUCCESS": 1}

    def test_uncovered_tier0_uses_most_recent_p1_only(self) -> None:
        gt = compute_ground_truth(make_mini_dataset(), make_config())
        assert gt.uncovered_tier0_service_ids == ("svc-mid",)

    def test_mttr_by_criticality_filters_to_30_day_window(self) -> None:
        gt = compute_ground_truth(make_mini_dataset(), make_config())
        # TIER_0: (40 + 50 + 90) / 3 = 60.0; TIER_2: 30.0; inc-old-edge (45d) excluded.
        assert gt.mttr_by_criticality_30d == {
            ServiceCriticality.TIER_0: 60.0,
            ServiceCriticality.TIER_2: 30.0,
        }

    def test_sla_breach_rate_uses_tier_sla_and_handles_fractions(self) -> None:
        gt = compute_ground_truth(make_mini_dataset(), make_config())
        # Enterprise SLA=60m: inc-hist-core(40m), inc-old-core-uncovered(50m),
        # inc-hist-mid(90m) -> 1/3 = 0.3333. Standard SLA=120m: inc-old-edge(60m)=0.0.
        assert gt.sla_breach_rate_by_tier == {
            CustomerTier.ENTERPRISE: 0.3333,
            CustomerTier.STANDARD: 0.0,
        }

    def test_top_p1_services_truncates_to_three_and_breaks_ties_by_id(self) -> None:
        gt = compute_ground_truth(make_mini_dataset(), make_config())
        assert [
            (s.service_id, s.p1_count, s.top_root_cause) for s in gt.top_p1_services
        ] == [
            ("svc-core", 3, "Mode A"),
            ("svc-edge", 1, "Mode B"),
            ("svc-leaf", 1, "Mode C"),
        ]

    def test_escalations_by_team_filters_to_90_day_window(self) -> None:
        gt = compute_ground_truth(make_mini_dataset(), make_config())
        assert gt.escalations_by_team_90d == {"team-a": 1}

    @pytest.mark.parametrize(
        ("field", "unknown_id"),
        [
            ("core_service_id", "svc-missing"),
            ("failing_service_id", "svc-missing"),
        ],
    )
    def test_rejects_unknown_service_id_in_config(
        self, field: str, unknown_id: str
    ) -> None:
        with pytest.raises(ValueError, match="Unknown service_id"):
            compute_ground_truth(
                make_mini_dataset(), make_config(**{field: unknown_id})
            )

    def test_fails_fast_when_no_open_incident_exists(self) -> None:
        ds = make_mini_dataset(
            incidents=(
                Incident(
                    "inc-inv",
                    "svc-core",
                    IncidentSeverity.P1,
                    IncidentStatus.INVESTIGATING,
                    BASE_TIME - timedelta(minutes=10),
                    None,
                    "Mode A",
                    "rb-core",
                ),
            )
        )
        with pytest.raises(ValueError, match="No matching active incident"):
            compute_ground_truth(ds, make_config())

    def test_runs_cleanly_on_default_generated_dataset(self) -> None:
        dataset = generate_dataset()
        cfg = GroundTruthConfig(reference_time=DEFAULT_REFERENCE_TIME)

        gt = compute_ground_truth(dataset, cfg)

        # inc-002 is the oldest (most urgent) active P1 (18m elapsed vs 15m SLA).
        assert gt.active_p1_context.incident_id == "inc-002"
        assert gt.sla_response_states["inc-001"] is SlaResponseState.APPROACHING
        assert gt.sla_response_states["inc-002"] is SlaResponseState.BREACHED
        assert len(gt.downstream_service_ids) > 0
        assert len(gt.impacted_enterprise_customer_ids) == 5
        assert len(gt.uncovered_tier0_service_ids) == 2
        assert len(gt.top_p1_services) == 3
