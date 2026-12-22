"""Protocols, domain exceptions, and immutable DTOs for Operational Memory."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime
from typing import Literal, Protocol

from agent_memory.data.ground_truth import CONFLICT_HTTP_STATUS, SlaResponseState
from agent_memory.data.models import (
    SLA,
    ActionType,
    AgentAction,
    Customer,
    Incident,
    IncidentSeverity,
    IncidentStatus,
    OntologyDataset,
    Runbook,
    Service,
)

TraversalDirection = Literal["upstream", "downstream", "both"]

DEFAULT_TRAVERSAL_DEPTH = 5
DEFAULT_RUNBOOK_TOP_K = 3
DEFAULT_AGENT_ID = "agent-operational"


class EntityNotFoundError(LookupError):
    """Raised when a requested ontology entity does not exist in the store."""

    def __init__(self, entity_type: str, entity_id: str) -> None:
        _require_non_empty(entity_type, "entity_type")
        _require_non_empty(entity_id, "entity_id")
        self.entity_type = entity_type
        self.entity_id = entity_id
        super().__init__(f"{entity_type} not found: {entity_id}")


class ConcurrencyConflictError(RuntimeError):
    """Raised when an incident mutation fails optimistic _etag validation (412)."""

    def __init__(
        self,
        incident_id: str,
        expected_etag: str,
        actual_etag: str | None = None,
        status_code: int = CONFLICT_HTTP_STATUS,
    ) -> None:
        _require_non_empty(incident_id, "incident_id")
        _require_non_empty(expected_etag, "expected_etag")
        if actual_etag is not None:
            _require_non_empty(actual_etag, "actual_etag")
        self.incident_id = incident_id
        self.expected_etag = expected_etag
        self.actual_etag = actual_etag
        self.status_code = status_code
        actual_detail = (
            f", current _etag is {actual_etag}" if actual_etag is not None else ""
        )
        super().__init__(
            f"HTTP {status_code} concurrency conflict on {incident_id}: "
            f"expected _etag {expected_etag}{actual_detail}"
        )


@dataclass(frozen=True, slots=True)
class OperationMetrics:
    """Latency, Request Unit (RU), and partition-routing telemetry for a store call."""

    latency_ms: float
    ru_charge: float
    cross_partition: bool = False

    def __post_init__(self) -> None:
        _require_non_negative_finite(self.latency_ms, "latency_ms")
        _require_non_negative_finite(self.ru_charge, "ru_charge")


@dataclass(frozen=True, slots=True)
class IncidentRecord:
    """An Incident paired with its Cosmos DB optimistic-concurrency _etag."""

    incident: Incident
    etag: str

    def __post_init__(self) -> None:
        _require_non_empty(self.etag, "etag")


@dataclass(frozen=True, slots=True)
class IncidentContext:
    """Enriched operational snapshot for a single incident and its direct impact."""

    incident: Incident
    etag: str
    service: Service
    sla: SLA
    elapsed_min: float
    sla_response_state: SlaResponseState
    impacted_customers: tuple[Customer, ...]
    recent_actions: tuple[AgentAction, ...]
    metrics: OperationMetrics

    def __post_init__(self) -> None:
        _require_non_empty(self.etag, "etag")
        _require_non_negative_finite(self.elapsed_min, "elapsed_min")


@dataclass(frozen=True, slots=True)
class DependencyTraversal:
    """Multi-hop dependency graph traversal result starting from a root service."""

    root_service_id: str
    upstream_service_ids: tuple[str, ...]
    downstream_service_ids: tuple[str, ...]
    impacted_customers: tuple[Customer, ...]
    linked_incidents: tuple[Incident, ...]
    metrics: OperationMetrics

    def __post_init__(self) -> None:
        _require_non_empty(self.root_service_id, "root_service_id")


@dataclass(frozen=True, slots=True)
class RunbookMatch:
    """A candidate runbook scored by hybrid vector and lexical relevance."""

    runbook: Runbook
    score: float
    vector_score: float
    lexical_score: float

    def __post_init__(self) -> None:
        _require_unit_interval(self.score, "score")
        _require_unit_interval(self.vector_score, "vector_score")
        _require_unit_interval(self.lexical_score, "lexical_score")


@dataclass(frozen=True, slots=True)
class RunbookSearchResult:
    """Ranked runbook candidates for a service and symptom query."""

    service_id: str
    query: str
    matches: tuple[RunbookMatch, ...]
    metrics: OperationMetrics

    def __post_init__(self) -> None:
        _require_non_empty(self.service_id, "service_id")


class EmbeddingProvider(Protocol):
    """Contract for generating fixed-dimension numeric embeddings for text."""

    @property
    def dimensions(self) -> int:
        """Return the fixed dimensionality of emitted embedding vectors."""
        ...

    def embed(self, text: str) -> tuple[float, ...]:
        """Convert input text into a deterministic or model-backed float vector."""
        ...


class OntologyStore(Protocol):
    """Contract shared by local Cosmos-compatible and Azure Cosmos DB backends."""

    def load_dataset(
        self, dataset: OntologyDataset, reference_time: datetime
    ) -> None:
        """Load an OntologyDataset snapshot anchored to a timezone-aware clock.

        Raises `ValueError` if `reference_time` is naive.
        """
        ...

    def get_incident_context(
        self, incident_id: str, *, as_of: datetime | None = None
    ) -> IncidentContext:
        """Fetch an incident with its _etag, service, SLA, direct subscribers
        (ordered by `customer_id ASC`), and actions (ordered by
        `(executed_at ASC, action_id ASC)`).

        Defaults `as_of` to the loaded `reference_time`. Raises `ValueError` if
        `as_of` is naive or precedes `incident.opened_at`, and
        `EntityNotFoundError` if `incident_id` does not exist.
        """
        ...

    def list_active_incidents(
        self,
    ) -> tuple[tuple[IncidentRecord, ...], OperationMetrics]:
        """Return non-RESOLVED incidents with current _etags, ordered by
        `(opened_at ASC, incident_id ASC)`.
        """
        ...

    def traverse_dependencies(
        self,
        service_id: str,
        *,
        depth: int = DEFAULT_TRAVERSAL_DEPTH,
        direction: TraversalDirection = "both",
    ) -> DependencyTraversal:
        """Walk service dependencies up to `depth` hops (excluding `service_id`
        from upstream/downstream tuples, sorted by ID).

        `impacted_customers` includes distinct customers subscribed to
        `service_id` or any traversed service (sorted by `customer_id`).
        `linked_incidents` includes active and resolved incidents on traversed
        services only (excluding `service_id`, sorted by `incident_id`).
        Raises `ValueError` for `depth <= 0` or invalid `direction`, and
        `EntityNotFoundError` if `service_id` does not exist.
        """
        ...

    def find_runbooks(
        self,
        service_id: str,
        symptom_query: str,
        *,
        top_k: int = DEFAULT_RUNBOOK_TOP_K,
    ) -> RunbookSearchResult:
        """Rank runbooks for `service_id` using hybrid vector + lexical scoring,
        breaking score ties by `runbook_id ASC`.

        Raises `ValueError` for `top_k <= 0` and `EntityNotFoundError` if
        `service_id` does not exist.
        """
        ...

    def log_agent_action(
        self,
        incident_id: str,
        action_type: ActionType,
        summary: str,
        outcome: str,
        *,
        agent_id: str = DEFAULT_AGENT_ID,
        executed_at: datetime | None = None,
    ) -> tuple[AgentAction, OperationMetrics]:
        """Append an immutable AgentAction record to an incident's partition.

        Defaults `executed_at` to the loaded `reference_time`. Raises
        `ValueError` for blank strings or naive `executed_at`, and
        `EntityNotFoundError` if `incident_id` does not exist.
        """
        ...

    def update_incident_status(
        self,
        incident_id: str,
        new_status: IncidentStatus,
        etag: str,
        *,
        resolved_at: datetime | None = None,
    ) -> tuple[IncidentRecord, OperationMetrics]:
        """Update an incident's status if `_etag == etag`, returning the updated
        record with a rotated `_etag`.

        Raises `ConcurrencyConflictError` (HTTP 412) on stale `_etag`,
        `EntityNotFoundError` if `incident_id` does not exist, and `ValueError`
        for blank `etag`, naive `resolved_at`, or `RESOLVED` without valid
        `resolved_at`.
        """
        ...

    def query_incidents(
        self,
        *,
        service_id: str | None = None,
        severity: IncidentSeverity | None = None,
        status: IncidentStatus | None = None,
        root_cause: str | None = None,
    ) -> tuple[tuple[Incident, ...], OperationMetrics]:
        """Run a filtered cross-partition incident scan ordered by `incident_id`."""
        ...

    def query_agent_actions(
        self,
        *,
        incident_id: str | None = None,
        action_type: ActionType | None = None,
    ) -> tuple[tuple[AgentAction, ...], OperationMetrics]:
        """Run a filtered agent-action scan (single-partition when `incident_id`
        is set), ordered by `(executed_at ASC, action_id ASC)`.
        """
        ...

    def list_services(self) -> tuple[tuple[Service, ...], OperationMetrics]:
        """Return all registered services ordered by `service_id ASC`."""
        ...


def _require_non_empty(value: str, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")


def _require_non_negative_finite(value: float, field_name: str) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError(f"{field_name} must be a non-negative finite number")


def _require_unit_interval(value: float, field_name: str) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, int | float)
        or not math.isfinite(value)
        or not 0.0 <= value <= 1.0
    ):
        raise ValueError(f"{field_name} must be a finite number in [0.0, 1.0]")
