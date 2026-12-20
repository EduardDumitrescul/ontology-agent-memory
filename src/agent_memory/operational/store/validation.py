"""Shared backend-agnostic validation, embedding, and SLA helpers."""

from __future__ import annotations

import math
import time
from collections.abc import Iterable
from datetime import datetime

from agent_memory.data.ground_truth import APPROACHING_SLA_RATIO, SlaResponseState
from agent_memory.data.models import OntologyDataset
from agent_memory.operational.store.protocols import (
    EmbeddingProvider,
    OperationMetrics,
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
    if not all(math.isfinite(x) for x in vector):
        raise ValueError("Embedder returned non-finite vector values")
    return vector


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


def require_non_empty(value: str, field_name: str) -> None:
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


def require_positive_int(value: int, field_name: str) -> None:
    """Raise ValueError if `value` is not a positive non-bool integer."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{field_name} must be a positive integer")


def _unique_ids(ids: Iterable[str], label: str) -> set[str]:
    seen: set[str] = set()
    for value in ids:
        if value in seen:
            raise ValueError(f"Duplicate {label}: {value}")
        seen.add(value)
    return seen
