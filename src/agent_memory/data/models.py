"""Immutable domain models for the Enterprise IT / Support Ops ontology."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
from enum import StrEnum
from typing import Any


class CustomerTier(StrEnum):
    ENTERPRISE = "Enterprise"
    BUSINESS = "Business"
    STANDARD = "Standard"


class ServiceCriticality(StrEnum):
    TIER_0 = "Tier-0"
    TIER_1 = "Tier-1"
    TIER_2 = "Tier-2"


class IncidentSeverity(StrEnum):
    P1 = "P1"
    P2 = "P2"
    P3 = "P3"


class IncidentStatus(StrEnum):
    OPEN = "OPEN"
    INVESTIGATING = "INVESTIGATING"
    MITIGATED = "MITIGATED"
    RESOLVED = "RESOLVED"


class ActionType(StrEnum):
    DIAGNOSE = "DIAGNOSE"
    MITIGATE = "MITIGATE"
    ESCALATE = "ESCALATE"
    NOTE = "NOTE"


def _require_non_empty(value: str, field_name: str) -> None:
    if not value or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")


@dataclass(frozen=True, slots=True)
class Customer:
    customer_id: str
    name: str
    tier: CustomerTier
    region: str

    def __post_init__(self) -> None:
        _require_non_empty(self.customer_id, "customer_id")
        _require_non_empty(self.name, "name")
        _require_non_empty(self.region, "region")


@dataclass(frozen=True, slots=True)
class SLA:
    sla_id: str
    tier: CustomerTier
    response_target_min: int
    resolution_target_min: int
    escalation_channel: str

    def __post_init__(self) -> None:
        _require_non_empty(self.sla_id, "sla_id")
        _require_non_empty(self.escalation_channel, "escalation_channel")
        if self.response_target_min <= 0:
            raise ValueError("response_target_min must be positive")
        if self.resolution_target_min < self.response_target_min:
            raise ValueError("resolution_target_min must be >= response_target_min")


@dataclass(frozen=True, slots=True)
class Service:
    service_id: str
    name: str
    criticality: ServiceCriticality
    owner_team: str
    sla_id: str

    def __post_init__(self) -> None:
        _require_non_empty(self.service_id, "service_id")
        _require_non_empty(self.name, "name")
        _require_non_empty(self.owner_team, "owner_team")
        _require_non_empty(self.sla_id, "sla_id")


@dataclass(frozen=True, slots=True)
class Subscription:
    customer_id: str
    service_id: str

    def __post_init__(self) -> None:
        _require_non_empty(self.customer_id, "customer_id")
        _require_non_empty(self.service_id, "service_id")


@dataclass(frozen=True, slots=True)
class ServiceDependency:
    service_id: str
    depends_on_service_id: str

    def __post_init__(self) -> None:
        _require_non_empty(self.service_id, "service_id")
        _require_non_empty(self.depends_on_service_id, "depends_on_service_id")
        if self.service_id == self.depends_on_service_id:
            raise ValueError("A service cannot depend on itself")


@dataclass(frozen=True, slots=True)
class Runbook:
    runbook_id: str
    service_id: str
    title: str
    symptoms: str
    steps_markdown: str
    version: str

    def __post_init__(self) -> None:
        _require_non_empty(self.runbook_id, "runbook_id")
        _require_non_empty(self.service_id, "service_id")
        _require_non_empty(self.title, "title")
        _require_non_empty(self.symptoms, "symptoms")
        _require_non_empty(self.steps_markdown, "steps_markdown")
        _require_non_empty(self.version, "version")


@dataclass(frozen=True, slots=True)
class Incident:
    incident_id: str
    service_id: str
    severity: IncidentSeverity
    status: IncidentStatus
    opened_at: datetime
    resolved_at: datetime | None
    root_cause: str
    runbook_id: str | None

    def __post_init__(self) -> None:
        _require_non_empty(self.incident_id, "incident_id")
        _require_non_empty(self.service_id, "service_id")
        _require_non_empty(self.root_cause, "root_cause")
        if self.resolved_at is not None and self.resolved_at < self.opened_at:
            raise ValueError("resolved_at cannot precede opened_at")
        if self.status is IncidentStatus.RESOLVED and self.resolved_at is None:
            raise ValueError("RESOLVED incidents must specify resolved_at")


@dataclass(frozen=True, slots=True)
class AgentAction:
    action_id: str
    incident_id: str
    agent_id: str
    action_type: ActionType
    summary: str
    outcome: str
    executed_at: datetime

    def __post_init__(self) -> None:
        _require_non_empty(self.action_id, "action_id")
        _require_non_empty(self.incident_id, "incident_id")
        _require_non_empty(self.agent_id, "agent_id")
        _require_non_empty(self.summary, "summary")
        _require_non_empty(self.outcome, "outcome")


@dataclass(frozen=True, slots=True)
class OntologyDataset:
    customers: tuple[Customer, ...]
    slas: tuple[SLA, ...]
    services: tuple[Service, ...]
    subscriptions: tuple[Subscription, ...]
    service_dependencies: tuple[ServiceDependency, ...]
    runbooks: tuple[Runbook, ...]
    incidents: tuple[Incident, ...]
    agent_actions: tuple[AgentAction, ...]


def serialize_record(record: Any) -> dict[str, Any]:
    """Convert a frozen ontology dataclass to a JSON/CSV-friendly dictionary."""
    raw = asdict(record)
    return {key: _serialize_value(value) for key, value in raw.items()}


def _serialize_value(value: Any) -> Any:
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, StrEnum):
        return value.value
    return value


def ontology_schema_summary() -> dict[str, Any]:
    """Return canonical ontology entity types, relationships, and enum values."""
    return {
        "entities": [
            "Customer",
            "SLA",
            "Service",
            "Subscription",
            "ServiceDependency",
            "Runbook",
            "Incident",
            "AgentAction",
        ],
        "relationships": [
            "Customer -> Subscription -> Service",
            "Service -> ServiceDependency -> Service (depends_on)",
            "Service -> SLA (governed_by)",
            "Incident -> Service (impacts)",
            "Incident -> Runbook (resolved_by)",
            "Service -> Runbook (documented_by)",
            "Incident -> AgentAction (records)",
        ],
        "enums": {
            "CustomerTier": [e.value for e in CustomerTier],
            "ServiceCriticality": [e.value for e in ServiceCriticality],
            "IncidentSeverity": [e.value for e in IncidentSeverity],
            "IncidentStatus": [e.value for e in IncidentStatus],
            "ActionType": [e.value for e in ActionType],
        },
    }
