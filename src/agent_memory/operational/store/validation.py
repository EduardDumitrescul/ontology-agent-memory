"""Shared backend-agnostic validation, adjacency, scoring, and SLA helpers."""

from __future__ import annotations

import math
import time
from collections.abc import Iterable, Sequence
from datetime import datetime
from typing import Any

from agent_memory.data.ground_truth import APPROACHING_SLA_RATIO, SlaResponseState
from agent_memory.data.models import (
    ActionType,
    IncidentSeverity,
    IncidentStatus,
    OntologyDataset,
    Runbook,
)
from agent_memory.operational.store.embeddings import hybrid_similarity_score
from agent_memory.operational.store.protocols import (
    EmbeddingProvider,
    OperationMetrics,
    RunbookMatch,
)

CATALOG_PARTITION_KEY = "catalog"
VALID_TRAVERSAL_DIRECTIONS = frozenset({"upstream", "downstream", "both"})


def validate_dataset(dataset: OntologyDataset) -> None:
    """Fail fast on duplicate primary keys, dangling foreign keys, or naive times."""
    customer_ids = _unique_ids(
        (c.customer_id for c in dataset.customers), "customer_id"
    )
    sla_ids = _unique_ids((s.sla_id for s in dataset.slas), "sla_id")
    service_ids = _unique_ids((s.service_id for s in dataset.services), "service_id")
    runbook_ids = _unique_ids((r.runbook_id for r in dataset.runbooks), "runbook_id")
    incident_ids = _unique_ids(
        (i.incident_id for i in dataset.incidents), "incident_id"
    )
    _unique_ids((a.action_id for a in dataset.agent_actions), "action_id")

    for svc in dataset.services:
        if svc.sla_id not in sla_ids:
            raise ValueError(f"Service {svc.service_id} references unknown sla_id")
    for sub in dataset.subscriptions:
        if sub.customer_id not in customer_ids or sub.service_id not in service_ids:
            raise ValueError(f"Subscription references unknown entity: {sub}")
    for dep in dataset.service_dependencies:
        if (
            dep.service_id not in service_ids
            or dep.depends_on_service_id not in service_ids
        ):
            raise ValueError(f"ServiceDependency references unknown service: {dep}")
    for rb in dataset.runbooks:
        if rb.service_id not in service_ids:
            raise ValueError(f"Runbook {rb.runbook_id} references unknown service_id")
    for inc in dataset.incidents:
        if inc.service_id not in service_ids:
            raise ValueError(f"Incident {inc.incident_id} references unknown service")
        if inc.runbook_id is not None and inc.runbook_id not in runbook_ids:
            raise ValueError(f"Incident {inc.incident_id} references unknown runbook")
        require_tz_aware(inc.opened_at, f"incident {inc.incident_id} opened_at")
        if inc.resolved_at is not None:
            require_tz_aware(
                inc.resolved_at, f"incident {inc.incident_id} resolved_at"
            )
    for act in dataset.agent_actions:
        if act.incident_id not in incident_ids:
            raise ValueError(f"AgentAction {act.action_id} references unknown incident")
        require_tz_aware(act.executed_at, f"action {act.action_id} executed_at")


def index_service_relations(
    dataset: OntologyDataset,
) -> tuple[
    dict[str, tuple[str, ...]],
    dict[str, tuple[str, ...]],
    dict[str, tuple[str, ...]],
]:
    """Index sorted `(depends_on, depended_on_by, subscribed_customers)` per svc."""
    depends_on: dict[str, set[str]] = {}
    depended_on_by: dict[str, set[str]] = {}
    for dep in dataset.service_dependencies:
        depends_on.setdefault(dep.service_id, set()).add(dep.depends_on_service_id)
        depended_on_by.setdefault(dep.depends_on_service_id, set()).add(
            dep.service_id
        )

    subs_by_service: dict[str, set[str]] = {}
    for sub in dataset.subscriptions:
        subs_by_service.setdefault(sub.service_id, set()).add(sub.customer_id)

    return (
        {k: tuple(sorted(v)) for k, v in depends_on.items()},
        {k: tuple(sorted(v)) for k, v in depended_on_by.items()},
        {k: tuple(sorted(v)) for k, v in subs_by_service.items()},
    )


def rank_runbooks(
    symptom_query: str,
    query_vector: Sequence[float],
    candidates: Iterable[tuple[Runbook, str, Sequence[float]]],
    *,
    top_k: int,
) -> tuple[RunbookMatch, ...]:
    """Score `(runbook, search_text, embedding)` candidates and return top `top_k`."""
    scored: list[RunbookMatch] = []
    for runbook, search_text, embedding in candidates:
        combined, vec_score, lex_score = hybrid_similarity_score(
            symptom_query, search_text, query_vector, embedding
        )
        scored.append(
            RunbookMatch(
                runbook=runbook,
                score=combined,
                vector_score=vec_score,
                lexical_score=lex_score,
            )
        )
    scored.sort(key=lambda m: (-m.score, m.runbook.runbook_id))
    return tuple(scored[:top_k])


def validate_log_action_inputs(
    incident_id: str,
    action_type: ActionType,
    summary: str,
    outcome: str,
    agent_id: str,
    executed_at: datetime | None,
) -> None:
    """Validate all arguments to `OntologyStore.log_agent_action` upfront."""
    require_non_empty(incident_id, "incident_id")
    require_non_empty(summary, "summary")
    require_non_empty(outcome, "outcome")
    require_non_empty(agent_id, "agent_id")
    if not isinstance(action_type, ActionType):
        raise ValueError("action_type must be an ActionType")
    if executed_at is not None:
        require_tz_aware(executed_at, "executed_at")


def validate_status_update_inputs(
    incident_id: str,
    new_status: IncidentStatus,
    etag: str,
    resolved_at: datetime | None,
) -> None:
    """Validate all arguments to `OntologyStore.update_incident_status` upfront."""
    require_non_empty(incident_id, "incident_id")
    require_non_empty(etag, "etag")
    if not isinstance(new_status, IncidentStatus):
        raise ValueError("new_status must be an IncidentStatus")
    if resolved_at is not None:
        require_tz_aware(resolved_at, "resolved_at")
        if new_status is not IncidentStatus.RESOLVED:
            raise ValueError("resolved_at is only valid when new_status is RESOLVED")
    elif new_status is IncidentStatus.RESOLVED:
        raise ValueError("RESOLVED status requires a timezone-aware resolved_at")


def validate_incident_query_filters(
    *,
    service_id: str | None,
    severity: IncidentSeverity | None,
    status: IncidentStatus | None,
    root_cause: str | None,
) -> None:
    """Validate filter parameters for `OntologyStore.query_incidents`."""
    if service_id is not None:
        require_non_empty(service_id, "service_id")
    if root_cause is not None:
        require_non_empty(root_cause, "root_cause")
    if severity is not None and not isinstance(severity, IncidentSeverity):
        raise ValueError("severity must be an IncidentSeverity")
    if status is not None and not isinstance(status, IncidentStatus):
        raise ValueError("status must be an IncidentStatus")


def validate_action_query_filters(
    *,
    incident_id: str | None,
    action_type: ActionType | None,
) -> None:
    """Validate filter parameters for `OntologyStore.query_agent_actions`."""
    if incident_id is not None:
        require_non_empty(incident_id, "incident_id")
    if action_type is not None and not isinstance(action_type, ActionType):
        raise ValueError("action_type must be an ActionType")


def classify_sla_response(elapsed_min: float, target_min: int) -> SlaResponseState:
    """Classify active incident response time against SLA target thresholds."""
    if elapsed_min > target_min:
        return SlaResponseState.BREACHED
    if elapsed_min >= target_min * APPROACHING_SLA_RATIO:
        return SlaResponseState.APPROACHING
    return SlaResponseState.WITHIN_TARGET


def embed_checked(
    embedder: EmbeddingProvider, expected_dim: int, text: str
) -> tuple[float, ...]:
    """Generate an embedding and verify exact dimensionality and finiteness."""
    vector = embedder.embed(text)
    if len(vector) != expected_dim:
        raise ValueError(
            f"Embedder returned {len(vector)} dims, expected {expected_dim}"
        )
    if not all(
        not isinstance(x, bool)
        and isinstance(x, int | float)
        and math.isfinite(x)
        for x in vector
    ):
        raise ValueError("Embedder returned non-finite vector values")
    return tuple(float(x) for x in vector)


def make_metrics(
    start: float, ru_charge: float, *, cross_partition: bool
) -> OperationMetrics:
    """Create OperationMetrics measuring elapsed milliseconds since `start`."""
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return OperationMetrics(
        latency_ms=elapsed_ms,
        ru_charge=round(ru_charge, 2),
        cross_partition=cross_partition,
    )


def require_str(value: Any, field_name: str) -> None:
    """Raise ValueError if `value` is not a string."""
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string")


def require_non_empty(value: Any, field_name: str) -> None:
    """Raise ValueError if `value` is not a non-empty string."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")


def require_tz_aware(value: datetime, field_name: str) -> None:
    """Raise ValueError if `value` is not a timezone-aware datetime."""
    if (
        not isinstance(value, datetime)
        or value.tzinfo is None
        or value.utcoffset() is None
    ):
        raise ValueError(f"{field_name} must be timezone-aware")


def require_positive_int(value: Any, field_name: str) -> None:
    """Raise ValueError if `value` is not a positive non-bool integer."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{field_name} must be a positive integer")


def require_direction(value: Any) -> None:
    """Raise ValueError if `value` is not a valid traversal direction."""
    if not isinstance(value, str) or value not in VALID_TRAVERSAL_DIRECTIONS:
        allowed = ", ".join(sorted(VALID_TRAVERSAL_DIRECTIONS))
        raise ValueError(f"direction must be one of: {allowed}")


def _unique_ids(ids: Iterable[str], label: str) -> set[str]:
    seen: set[str] = set()
    for value in ids:
        if value in seen:
            raise ValueError(f"Duplicate {label}: {value}")
        seen.add(value)
    return seen
