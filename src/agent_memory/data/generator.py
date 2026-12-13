"""Data-driven deterministic Enterprise IT ontology dataset generator."""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from agent_memory.data.models import (
    ActionType,
    AgentAction,
    Incident,
    IncidentSeverity,
    IncidentStatus,
    OntologyDataset,
    Runbook,
    Service,
    ServiceCriticality,
)
from agent_memory.data.seed_catalog import SeedCatalog, load_seed_catalog

DEFAULT_REFERENCE_TIME = datetime(2026, 12, 1, 12, 0, 0, tzinfo=UTC)

_SEVERITIES = (IncidentSeverity.P1, IncidentSeverity.P2, IncidentSeverity.P3)
_SEVERITY_WEIGHTS = (0.25, 0.45, 0.30)
_AGENT_IDS = ("agent-triage-01", "agent-remediate-02", "agent-escalate-03")
_RESOLUTION_RANGE_MIN: dict[ServiceCriticality, tuple[int, int]] = {
    ServiceCriticality.TIER_0: (25, 95),
    ServiceCriticality.TIER_1: (45, 220),
    ServiceCriticality.TIER_2: (90, 520),
}
_DEFAULT_RUNBOOKS_PER_CRITICALITY: tuple[tuple[ServiceCriticality, int], ...] = (
    (ServiceCriticality.TIER_0, 2),
    (ServiceCriticality.TIER_1, 2),
    (ServiceCriticality.TIER_2, 1),
)
_DEFAULT_FALLBACK_RUNBOOKS = 1

_ACTIVE_P1_BASE_AGE_MIN = 10
_ACTIVE_P1_AGE_STEP_MIN = 8
_ACTIVE_P2_BASE_AGE_MIN = 25
_ACTIVE_P2_AGE_STEP_MIN = 10
_UNCOVERED_P1_HOUR_OFFSET = 3
_UNCOVERED_P1_DURATION_MIN = 80
_HISTORICAL_MIN_DAYS_AGO = 3
_P1_RESOLUTION_FACTOR = 0.85
_P1_ESCALATION_PROBABILITY = 0.35
_MITIGATION_SUCCESS_PROBABILITY = 0.80
_ACTION_BASE_DELAY_MIN = 3
_ACTION_STEP_DELAY_MIN = 7

_OUTCOME_IDENTIFIED = "IDENTIFIED"
_OUTCOME_ESCALATED = "ESCALATED"
_OUTCOME_SUCCESS = "SUCCESS"
_OUTCOME_PARTIAL = "PARTIAL"
_OUTCOME_LOGGED = "LOGGED"


@dataclass(frozen=True, slots=True)
class GeneratorConfig:
    seed: int = 42
    reference_time: datetime = DEFAULT_REFERENCE_TIME
    incident_count: int = 60
    active_p1_count: int = 2
    active_p2_count: int = 1
    uncovered_tier0_count: int = 2
    historical_window_days: int = 90
    min_actions_per_incident: int = 1
    max_actions_per_incident: int = 3
    runbooks_per_criticality: tuple[tuple[ServiceCriticality, int], ...] = (
        _DEFAULT_RUNBOOKS_PER_CRITICALITY
    )

    def __post_init__(self) -> None:
        if self.reference_time.tzinfo is None:
            raise ValueError("reference_time must be timezone-aware")
        if (
            min(
                self.active_p1_count,
                self.active_p2_count,
                self.uncovered_tier0_count,
            )
            < 0
        ):
            raise ValueError("Seeded incident counts must be non-negative")
        min_incidents = (
            self.active_p1_count + self.active_p2_count + self.uncovered_tier0_count
        )
        if self.incident_count < min_incidents:
            raise ValueError(f"incident_count must be >= {min_incidents}")
        if self.historical_window_days < _HISTORICAL_MIN_DAYS_AGO:
            raise ValueError(
                f"historical_window_days must be >= {_HISTORICAL_MIN_DAYS_AGO}"
            )
        if self.min_actions_per_incident < 1:
            raise ValueError("min_actions_per_incident must be >= 1")
        if self.max_actions_per_incident < self.min_actions_per_incident:
            raise ValueError(
                "max_actions_per_incident must be >= min_actions_per_incident"
            )
        seen: set[ServiceCriticality] = set()
        for criticality, count in self.runbooks_per_criticality:
            if count < 1:
                raise ValueError("runbooks_per_criticality counts must be >= 1")
            if criticality in seen:
                raise ValueError(f"Duplicate criticality in config: {criticality}")
            seen.add(criticality)


@dataclass(frozen=True, slots=True)
class _BuildContext:
    rng: random.Random
    catalog: SeedCatalog
    config: GeneratorConfig
    runbooks_by_service: dict[str, list[Runbook]]


def generate_dataset(
    *,
    catalog: SeedCatalog | None = None,
    config: GeneratorConfig | None = None,
) -> OntologyDataset:
    """Generate a deterministic Enterprise IT ontology dataset from a catalog."""
    resolved_catalog = catalog if catalog is not None else load_seed_catalog()
    resolved_config = config if config is not None else GeneratorConfig()
    _validate_catalog(resolved_catalog, resolved_config)

    runbooks = _build_runbooks(
        resolved_catalog, dict(resolved_config.runbooks_per_criticality)
    )
    ctx = _BuildContext(
        rng=random.Random(resolved_config.seed),
        catalog=resolved_catalog,
        config=resolved_config,
        runbooks_by_service=_index_runbooks(runbooks),
    )
    incidents = _build_incidents(ctx)
    actions = _build_agent_actions(ctx, incidents)

    return OntologyDataset(
        customers=resolved_catalog.customers,
        slas=resolved_catalog.slas,
        services=resolved_catalog.services,
        subscriptions=resolved_catalog.subscriptions,
        service_dependencies=resolved_catalog.service_dependencies,
        runbooks=runbooks,
        incidents=incidents,
        agent_actions=actions,
    )


def _validate_catalog(catalog: SeedCatalog, config: GeneratorConfig) -> None:
    if not catalog.services:
        raise ValueError("SeedCatalog must contain at least one service")
    if not catalog.failure_modes:
        raise ValueError("SeedCatalog must contain at least one failure mode")
    if config.uncovered_tier0_count > 0 and not catalog.novel_root_causes:
        raise ValueError(
            "SeedCatalog must contain novel_root_causes when uncovered_tier0_count > 0"
        )


def _build_runbooks(
    catalog: SeedCatalog,
    per_criticality: dict[ServiceCriticality, int],
) -> tuple[Runbook, ...]:
    runbooks: list[Runbook] = []
    modes = catalog.failure_modes
    for idx, service in enumerate(catalog.services):
        count = per_criticality.get(service.criticality, _DEFAULT_FALLBACK_RUNBOOKS)
        for offset in range(count):
            mode = modes[(idx + offset) % len(modes)]
            runbooks.append(
                Runbook(
                    runbook_id=f"rb-{len(runbooks) + 1:02d}",
                    service_id=service.service_id,
                    title=f"{service.name}: Mitigate {mode.root_cause}",
                    symptoms=f"{service.name} ({service.service_id}) — {mode.symptoms}",
                    steps_markdown=mode.mitigation_steps,
                    version=f"1.{offset}",
                )
            )
    return tuple(runbooks)


def _build_incidents(ctx: _BuildContext) -> tuple[Incident, ...]:
    tier0 = [
        s for s in ctx.catalog.services if s.criticality is ServiceCriticality.TIER_0
    ]
    tier1 = [
        s for s in ctx.catalog.services if s.criticality is ServiceCriticality.TIER_1
    ]
    p1_pool = tier0 or list(ctx.catalog.services)
    p2_pool = tier1 or list(ctx.catalog.services)
    uncovered_pool = tier0[ctx.config.active_p1_count :] or p1_pool

    incidents: list[Incident] = []
    incidents.extend(
        _build_active_incidents(
            ctx,
            p1_pool,
            ctx.config.active_p1_count,
            IncidentSeverity.P1,
            _ACTIVE_P1_BASE_AGE_MIN,
            _ACTIVE_P1_AGE_STEP_MIN,
            0,
            1,
        )
    )
    incidents.extend(
        _build_active_incidents(
            ctx,
            p2_pool,
            ctx.config.active_p2_count,
            IncidentSeverity.P2,
            _ACTIVE_P2_BASE_AGE_MIN,
            _ACTIVE_P2_AGE_STEP_MIN,
            2,
            len(incidents) + 1,
        )
    )
    incidents.extend(
        _build_uncovered_incidents(ctx, uncovered_pool, len(incidents) + 1)
    )
    while len(incidents) < ctx.config.incident_count:
        incidents.append(_sample_historical_incident(ctx, len(incidents) + 1))
    return tuple(incidents)


def _build_active_incidents(
    ctx: _BuildContext,
    pool: list[Service],
    count: int,
    severity: IncidentSeverity,
    base_age_min: int,
    age_step_min: int,
    mode_offset: int,
    start_index: int,
) -> list[Incident]:
    result: list[Incident] = []
    for idx in range(count):
        service = pool[idx % len(pool)]
        age_min = base_age_min + (idx * age_step_min)
        status = (
            IncidentStatus.INVESTIGATING
            if severity is IncidentSeverity.P1 and idx == 0
            else IncidentStatus.OPEN
        )
        mode = ctx.catalog.failure_modes[
            (idx + mode_offset) % len(ctx.catalog.failure_modes)
        ]
        result.append(
            Incident(
                incident_id=f"inc-{start_index + idx:03d}",
                service_id=service.service_id,
                severity=severity,
                status=status,
                opened_at=ctx.config.reference_time - timedelta(minutes=age_min),
                resolved_at=None,
                root_cause=mode.root_cause,
                runbook_id=ctx.runbooks_by_service[service.service_id][0].runbook_id,
            )
        )
    return result


def _build_uncovered_incidents(
    ctx: _BuildContext,
    pool: list[Service],
    start_index: int,
) -> list[Incident]:
    result: list[Incident] = []
    for idx in range(ctx.config.uncovered_tier0_count):
        service = pool[idx % len(pool)]
        opened = ctx.config.reference_time - timedelta(
            days=idx + 1, hours=_UNCOVERED_P1_HOUR_OFFSET
        )
        cause = ctx.catalog.novel_root_causes[idx % len(ctx.catalog.novel_root_causes)]
        result.append(
            Incident(
                incident_id=f"inc-{start_index + idx:03d}",
                service_id=service.service_id,
                severity=IncidentSeverity.P1,
                status=IncidentStatus.RESOLVED,
                opened_at=opened,
                resolved_at=opened + timedelta(minutes=_UNCOVERED_P1_DURATION_MIN),
                root_cause=cause,
                runbook_id=None,
            )
        )
    return result


def _sample_historical_incident(ctx: _BuildContext, index: int) -> Incident:
    service = ctx.rng.choice(ctx.catalog.services)
    severity = ctx.rng.choices(_SEVERITIES, weights=_SEVERITY_WEIGHTS, k=1)[0]
    opened_at = ctx.config.reference_time - timedelta(
        days=ctx.rng.randint(
            _HISTORICAL_MIN_DAYS_AGO, ctx.config.historical_window_days
        ),
        hours=ctx.rng.randint(0, 23),
    )
    duration = _sample_resolution_minutes(ctx.rng, service.criticality, severity)
    chosen_rb = ctx.rng.choice(ctx.runbooks_by_service[service.service_id])
    mode_idx = (index + len(service.service_id)) % len(ctx.catalog.failure_modes)
    return Incident(
        incident_id=f"inc-{index:03d}",
        service_id=service.service_id,
        severity=severity,
        status=IncidentStatus.RESOLVED,
        opened_at=opened_at,
        resolved_at=opened_at + timedelta(minutes=duration),
        root_cause=ctx.catalog.failure_modes[mode_idx].root_cause,
        runbook_id=chosen_rb.runbook_id,
    )


def _index_runbooks(runbooks: tuple[Runbook, ...]) -> dict[str, list[Runbook]]:
    by_service: dict[str, list[Runbook]] = {}
    for rb in runbooks:
        by_service.setdefault(rb.service_id, []).append(rb)
    return by_service


def _sample_resolution_minutes(
    rng: random.Random,
    criticality: ServiceCriticality,
    severity: IncidentSeverity,
) -> int:
    low, high = _RESOLUTION_RANGE_MIN[criticality]
    upper = (
        low + int((high - low) * _P1_RESOLUTION_FACTOR)
        if severity is IncidentSeverity.P1
        else high
    )
    return rng.randint(low, upper)


def _build_agent_actions(
    ctx: _BuildContext,
    incidents: tuple[Incident, ...],
) -> tuple[AgentAction, ...]:
    actions: list[AgentAction] = []
    for incident in incidents:
        count = ctx.rng.randint(
            ctx.config.min_actions_per_incident,
            ctx.config.max_actions_per_incident,
        )
        for step in range(count):
            actions.append(
                _build_action_for_step(ctx, incident, step, len(actions) + 1)
            )
    return tuple(actions)


def _build_action_for_step(
    ctx: _BuildContext,
    incident: Incident,
    step: int,
    counter: int,
) -> AgentAction:
    action_type, agent_id, summary, outcome = _choose_action_details(
        ctx.rng, incident, step
    )
    delay = _ACTION_BASE_DELAY_MIN + (step * _ACTION_STEP_DELAY_MIN)
    executed_at = min(
        incident.opened_at + timedelta(minutes=delay),
        incident.resolved_at or ctx.config.reference_time,
    )
    return AgentAction(
        action_id=f"act-{counter:03d}",
        incident_id=incident.incident_id,
        agent_id=agent_id,
        action_type=action_type,
        summary=summary,
        outcome=outcome,
        executed_at=executed_at,
    )


def _choose_action_details(
    rng: random.Random,
    incident: Incident,
    step: int,
) -> tuple[ActionType, str, str, str]:
    if step == 0:
        return (
            ActionType.DIAGNOSE,
            _AGENT_IDS[0],
            f"Correlated {incident.root_cause} on {incident.service_id}",
            _OUTCOME_IDENTIFIED,
        )
    if step >= 2:
        return (
            ActionType.NOTE,
            _AGENT_IDS[0],
            f"Recorded post-step verification note for {incident.incident_id}",
            _OUTCOME_LOGGED,
        )
    should_escalate = incident.runbook_id is None or (
        incident.severity is IncidentSeverity.P1
        and rng.random() < _P1_ESCALATION_PROBABILITY
    )
    if should_escalate:
        return (
            ActionType.ESCALATE,
            _AGENT_IDS[2],
            f"Escalated {incident.incident_id} to on-call owner",
            _OUTCOME_ESCALATED,
        )
    outcome = (
        _OUTCOME_SUCCESS
        if rng.random() < _MITIGATION_SUCCESS_PROBABILITY
        else _OUTCOME_PARTIAL
    )
    return (
        ActionType.MITIGATE,
        _AGENT_IDS[1],
        f"Executed {incident.runbook_id} for {incident.root_cause}",
        outcome,
    )
