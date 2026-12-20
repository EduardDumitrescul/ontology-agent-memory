"""Shared deterministic test datasets and builders."""

from datetime import UTC, datetime, timedelta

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


def make_empty_dataset() -> OntologyDataset:
    """Return an OntologyDataset with empty tuples for every collection."""
    return OntologyDataset(
        customers=(),
        slas=(),
        services=(),
        subscriptions=(),
        service_dependencies=(),
        runbooks=(),
        incidents=(),
        agent_actions=(),
    )


def make_mini_dataset(**overrides: object) -> OntologyDataset:
    """Small deterministic dataset with hand-verifiable answers across scenarios."""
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
            # Resolved P1 on svc-edge itself (excluded from upstream runbooks)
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
