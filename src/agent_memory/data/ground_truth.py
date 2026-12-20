"""Deterministic ground-truth calculator for the 12 evaluation benchmark scenarios."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import StrEnum

from agent_memory.data.models import (
    ActionType,
    CustomerTier,
    Incident,
    IncidentSeverity,
    IncidentStatus,
    OntologyDataset,
    ServiceCriticality,
)

APPROACHING_SLA_RATIO = 0.60
MTTR_WINDOW_DAYS = 30
ESCALATION_WINDOW_DAYS = 90
TOP_P1_SERVICE_LIMIT = 3
CONFLICT_HTTP_STATUS = 412


class SlaResponseState(StrEnum):
    """SLA response-time compliance state for an active incident."""

    WITHIN_TARGET = "WITHIN_TARGET"
    APPROACHING = "APPROACHING"
    BREACHED = "BREACHED"


@dataclass(frozen=True, slots=True)
class GroundTruthConfig:
    """Parameters controlling deterministic benchmark ground-truth calculation."""

    reference_time: datetime
    core_service_id: str = "svc-auth"
    failing_service_id: str = "svc-checkout"
    failure_mode: str = "Token cache exhaustion"

    def __post_init__(self) -> None:
        if self.reference_time.tzinfo is None:
            raise ValueError("reference_time must be timezone-aware")
        if not self.core_service_id.strip():
            raise ValueError("core_service_id must be non-empty")
        if not self.failing_service_id.strip():
            raise ValueError("failing_service_id must be non-empty")
        if not self.failure_mode.strip():
            raise ValueError("failure_mode must be non-empty")


@dataclass(frozen=True, slots=True)
class ActiveIncidentContext:
    """Direct operational context for an active incident (Scenario 1).

    `impacted_customer_ids` lists direct subscribers to `service_id`;
    transitive downstream Enterprise impact is computed in Scenario 5.
    """

    incident_id: str
    service_id: str
    sla_id: str
    impacted_customer_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class TopServiceP1Summary:
    """P1 incident volume and most frequent root cause for a single service."""

    service_id: str
    p1_count: int
    top_root_cause: str


@dataclass(frozen=True, slots=True)
class BenchmarkGroundTruth:
    """Expected deterministic answers across all 12 benchmark scenarios."""

    # Category A — Operational & Live State
    active_p1_context: ActiveIncidentContext
    sla_response_states: dict[str, SlaResponseState]
    mitigate_incident_id: str
    concurrency_incident_id: str
    expected_conflict_status: int
    # Category B — Multi-Hop Ontology Reasoning
    downstream_service_ids: tuple[str, ...]
    impacted_enterprise_customer_ids: tuple[str, ...]
    upstream_resolved_runbook_ids: tuple[str, ...]
    failure_mode_action_outcomes: dict[str, int]
    uncovered_tier0_service_ids: tuple[str, ...]
    # Category C — Governed Analytical Queries
    mttr_by_criticality_30d: dict[ServiceCriticality, float]
    sla_breach_rate_by_tier: dict[CustomerTier, float]
    top_p1_services: tuple[TopServiceP1Summary, ...]
    escalations_by_team_90d: dict[str, int]


def compute_ground_truth(
    dataset: OntologyDataset,
    config: GroundTruthConfig,
) -> BenchmarkGroundTruth:
    """Compute deterministic expected outputs for all 12 benchmark scenarios."""
    _validate_service_ids(dataset, config)
    active_p1 = _select_active_incident(dataset, severity=IncidentSeverity.P1)
    active_open = _select_active_incident(dataset, target_status=IncidentStatus.OPEN)
    downstream, enterprise_ids = _downstream_impact(dataset, config.core_service_id)

    return BenchmarkGroundTruth(
        active_p1_context=_build_active_context(dataset, active_p1),
        sla_response_states=_compute_sla_response_states(
            dataset, config.reference_time
        ),
        mitigate_incident_id=active_open.incident_id,
        concurrency_incident_id=active_p1.incident_id,
        expected_conflict_status=CONFLICT_HTTP_STATUS,
        downstream_service_ids=downstream,
        impacted_enterprise_customer_ids=enterprise_ids,
        upstream_resolved_runbook_ids=_upstream_runbooks(
            dataset, config.failing_service_id
        ),
        failure_mode_action_outcomes=_action_outcomes_for_mode(
            dataset, config.failure_mode
        ),
        uncovered_tier0_service_ids=_uncovered_tier0_services(dataset),
        mttr_by_criticality_30d=_mttr_by_criticality(dataset, config.reference_time),
        sla_breach_rate_by_tier=_sla_breach_rate_by_tier(dataset),
        top_p1_services=_top_p1_services(dataset),
        escalations_by_team_90d=_escalations_by_team(dataset, config.reference_time),
    )


def _validate_service_ids(dataset: OntologyDataset, config: GroundTruthConfig) -> None:
    service_ids = {s.service_id for s in dataset.services}
    for service_id in (config.core_service_id, config.failing_service_id):
        if service_id not in service_ids:
            raise ValueError(f"Unknown service_id in config: {service_id}")


def _select_active_incident(
    dataset: OntologyDataset,
    severity: IncidentSeverity | None = None,
    target_status: IncidentStatus | None = None,
) -> Incident:
    candidates = [
        inc
        for inc in dataset.incidents
        if inc.status is not IncidentStatus.RESOLVED
        and (severity is None or inc.severity is severity)
        and (target_status is None or inc.status is target_status)
    ]
    if not candidates:
        raise ValueError("No matching active incident found in dataset")
    # Pick the oldest (most urgent) matching active incident deterministically.
    return min(candidates, key=lambda inc: (inc.opened_at, inc.incident_id))


def _build_active_context(
    dataset: OntologyDataset, incident: Incident
) -> ActiveIncidentContext:
    services = {s.service_id: s for s in dataset.services}
    impacted = sorted(
        {
            sub.customer_id
            for sub in dataset.subscriptions
            if sub.service_id == incident.service_id
        }
    )
    return ActiveIncidentContext(
        incident_id=incident.incident_id,
        service_id=incident.service_id,
        sla_id=services[incident.service_id].sla_id,
        impacted_customer_ids=tuple(impacted),
    )


def _compute_sla_response_states(
    dataset: OntologyDataset, reference_time: datetime
) -> dict[str, SlaResponseState]:
    """Classify each active incident against its service's SLA response target."""
    services = {s.service_id: s for s in dataset.services}
    slas = {s.sla_id: s for s in dataset.slas}
    states: dict[str, SlaResponseState] = {}
    for inc in dataset.incidents:
        if inc.status is IncidentStatus.RESOLVED:
            continue
        target_min = slas[services[inc.service_id].sla_id].response_target_min
        elapsed_min = (reference_time - inc.opened_at).total_seconds() / 60
        if elapsed_min > target_min:
            states[inc.incident_id] = SlaResponseState.BREACHED
        elif elapsed_min >= target_min * APPROACHING_SLA_RATIO:
            states[inc.incident_id] = SlaResponseState.APPROACHING
        else:
            states[inc.incident_id] = SlaResponseState.WITHIN_TARGET
    return states


def _bfs(adjacency: dict[str, list[str]], start: str) -> tuple[str, ...]:
    """Return all reachable nodes from `start` via BFS, excluding `start` itself."""
    visited: set[str] = set()
    queue: deque[str] = deque(adjacency.get(start, ()))
    while queue:
        node = queue.popleft()
        if node in visited or node == start:
            continue
        visited.add(node)
        queue.extend(adjacency.get(node, ()))
    return tuple(sorted(visited))


def _downstream_impact(
    dataset: OntologyDataset, core_service_id: str
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Find transitive dependents of a core service and impacted Enterprise accounts."""
    dependents: dict[str, list[str]] = {}
    for dep in dataset.service_dependencies:
        dependents.setdefault(dep.depends_on_service_id, []).append(dep.service_id)
    downstream = _bfs(dependents, core_service_id)
    impacted_services = {core_service_id, *downstream}
    enterprise_ids = {
        c.customer_id for c in dataset.customers if c.tier is CustomerTier.ENTERPRISE
    }
    impacted_customers = sorted(
        {
            sub.customer_id
            for sub in dataset.subscriptions
            if sub.service_id in impacted_services and sub.customer_id in enterprise_ids
        }
    )
    return downstream, tuple(impacted_customers)


def _upstream_runbooks(
    dataset: OntologyDataset, failing_service_id: str
) -> tuple[str, ...]:
    """List runbooks that resolved prior incidents on upstream dependencies."""
    dependencies: dict[str, list[str]] = {}
    for dep in dataset.service_dependencies:
        dependencies.setdefault(dep.service_id, []).append(dep.depends_on_service_id)
    upstream = set(_bfs(dependencies, failing_service_id))
    runbook_ids = {
        inc.runbook_id
        for inc in dataset.incidents
        if inc.status is IncidentStatus.RESOLVED
        and inc.service_id in upstream
        and inc.runbook_id is not None
    }
    return tuple(sorted(runbook_ids))


def _action_outcomes_for_mode(
    dataset: OntologyDataset, failure_mode: str
) -> dict[str, int]:
    """Count past agent action outcomes on resolved incidents for a failure mode."""
    resolved_ids = {
        inc.incident_id
        for inc in dataset.incidents
        if inc.status is IncidentStatus.RESOLVED and inc.root_cause == failure_mode
    }
    counts = Counter(
        act.outcome for act in dataset.agent_actions if act.incident_id in resolved_ids
    )
    return dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))


def _uncovered_tier0_services(dataset: OntologyDataset) -> tuple[str, ...]:
    """Return Tier-0 services whose most recent P1 incident has no linked runbook."""
    tier0_ids = {
        s.service_id
        for s in dataset.services
        if s.criticality is ServiceCriticality.TIER_0
    }
    latest_p1: dict[str, Incident] = {}
    for inc in dataset.incidents:
        if inc.severity is not IncidentSeverity.P1 or inc.service_id not in tier0_ids:
            continue
        prev = latest_p1.get(inc.service_id)
        if prev is None or (inc.opened_at, inc.incident_id) > (
            prev.opened_at,
            prev.incident_id,
        ):
            latest_p1[inc.service_id] = inc
    return tuple(
        sorted(svc_id for svc_id, inc in latest_p1.items() if inc.runbook_id is None)
    )


def _mttr_by_criticality(
    dataset: OntologyDataset, reference_time: datetime
) -> dict[ServiceCriticality, float]:
    """Compute mean resolution minutes per criticality over the 30-day window."""
    cutoff = reference_time - timedelta(days=MTTR_WINDOW_DAYS)
    services = {s.service_id: s for s in dataset.services}
    buckets: dict[ServiceCriticality, list[float]] = {}
    for inc in dataset.incidents:
        if (
            inc.status is not IncidentStatus.RESOLVED
            or inc.resolved_at is None
            or inc.opened_at < cutoff
        ):
            continue
        crit = services[inc.service_id].criticality
        buckets.setdefault(crit, []).append(
            (inc.resolved_at - inc.opened_at).total_seconds() / 60
        )
    return {
        crit: round(sum(vals) / len(vals), 2)
        for crit, vals in sorted(buckets.items(), key=lambda item: item[0].value)
    }


def _sla_breach_rate_by_tier(dataset: OntologyDataset) -> dict[CustomerTier, float]:
    """Compute SLA breach rate per customer tier against each tier's own SLA."""
    customers = {c.customer_id: c for c in dataset.customers}
    tier_targets = {s.tier: s.resolution_target_min for s in dataset.slas}

    services_by_tier: dict[CustomerTier, set[str]] = {}
    for sub in dataset.subscriptions:
        tier = customers[sub.customer_id].tier
        services_by_tier.setdefault(tier, set()).add(sub.service_id)

    rates: dict[CustomerTier, float] = {}
    for tier in CustomerTier:
        tier_services = services_by_tier.get(tier)
        if not tier_services:
            continue
        if tier not in tier_targets:
            raise ValueError(f"Missing SLA definition for customer tier: {tier.value}")
        target_min = tier_targets[tier]
        durations = [
            (inc.resolved_at - inc.opened_at).total_seconds() / 60
            for inc in dataset.incidents
            if inc.status is IncidentStatus.RESOLVED
            and inc.resolved_at is not None
            and inc.service_id in tier_services
        ]
        if not durations:
            continue
        breached = sum(1 for minutes in durations if minutes > target_min)
        rates[tier] = round(breached / len(durations), 4)
    return rates


def _top_p1_services(dataset: OntologyDataset) -> tuple[TopServiceP1Summary, ...]:
    """Rank top P1 services by incident count, tie-breaking deterministically by ID."""
    causes_by_service: dict[str, Counter[str]] = {}
    for inc in dataset.incidents:
        if inc.severity is IncidentSeverity.P1:
            causes_by_service.setdefault(inc.service_id, Counter())[inc.root_cause] += 1
    ranked = sorted(
        causes_by_service.items(),
        key=lambda item: (-sum(item[1].values()), item[0]),
    )
    return tuple(
        TopServiceP1Summary(
            service_id=svc_id,
            p1_count=sum(causes.values()),
            top_root_cause=sorted(causes.items(), key=lambda c: (-c[1], c[0]))[0][0],
        )
        for svc_id, causes in ranked[:TOP_P1_SERVICE_LIMIT]
    )


def _escalations_by_team(
    dataset: OntologyDataset, reference_time: datetime
) -> dict[str, int]:
    """Count ESCALATE agent actions per owner team over the last 90 days."""
    cutoff = reference_time - timedelta(days=ESCALATION_WINDOW_DAYS)
    services = {s.service_id: s for s in dataset.services}
    incidents = {i.incident_id: i for i in dataset.incidents}
    counts = Counter(
        services[incidents[act.incident_id].service_id].owner_team
        for act in dataset.agent_actions
        if act.action_type is ActionType.ESCALATE and act.executed_at >= cutoff
    )
    return dict(sorted(counts.items()))
