"""In-memory Cosmos-compatible OntologyStore with /pk routing and _etag 412s."""

from __future__ import annotations

import math
import time
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Generic, TypeVar

from agent_memory.data.ground_truth import APPROACHING_SLA_RATIO, SlaResponseState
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
from agent_memory.operational.store.embeddings import (
    DeterministicHashEmbedder,
    hybrid_similarity_score,
)
from agent_memory.operational.store.protocols import (
    DEFAULT_AGENT_ID,
    DEFAULT_RUNBOOK_TOP_K,
    DEFAULT_TRAVERSAL_DEPTH,
    ConcurrencyConflictError,
    DependencyTraversal,
    EmbeddingProvider,
    EntityNotFoundError,
    IncidentContext,
    IncidentRecord,
    OperationMetrics,
    RunbookMatch,
    RunbookSearchResult,
    TraversalDirection,
)

CATALOG_PARTITION_KEY = "catalog"

_POINT_READ_RU = 1.0
_CONTEXT_POINT_READS = 3
_SINGLE_PARTITION_QUERY_RU = 2.5
_CROSS_PARTITION_PER_PART_RU = 1.2
_WRITE_RU = 5.0
_VALID_DIRECTIONS = frozenset({"upstream", "downstream", "both"})

_T = TypeVar("_T")


@dataclass(frozen=True, slots=True)
class _ServiceDoc:
    service: Service
    depends_on: tuple[str, ...]
    depended_on_by: tuple[str, ...]
    subscribed_customer_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _RunbookDoc:
    runbook: Runbook
    search_text: str
    embedding: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class _StoredItem(Generic[_T]):
    payload: _T
    version: int = 1

    @property
    def etag(self) -> str:
        return f'"v{self.version}"'


_StoredPayload = Customer | SLA | _ServiceDoc | _RunbookDoc | Incident | AgentAction
_PartitionMap = dict[str, dict[str, _StoredItem[_StoredPayload]]]


class LocalCosmosStore:
    """Partitioned in-memory Cosmos DB mirror implementing `OntologyStore`.

    Models single-container polymorphic partitioning (`/pk`):
    - `pk = incident_id`: `Incident` + its `AgentAction` records
    - `pk = service_id`: denormalized `Service` + embedded `Runbook` records
    - `pk = "catalog"`: read-heavy `Customer` and `SLA` records
    """

    def __init__(self, embedder: EmbeddingProvider | None = None) -> None:
        self._embedder: EmbeddingProvider = (
            embedder if embedder is not None else DeterministicHashEmbedder()
        )
        _require_positive_int(self._embedder.dimensions, "embedder.dimensions")
        self._embedding_dim: int = self._embedder.dimensions
        self._reference_time: datetime | None = None
        self._partitions: _PartitionMap = {}
        self._incident_pks: set[str] = set()
        self._service_pks: set[str] = set()
        self._action_ids: set[str] = set()
        self._action_seq: int = 0

    def load_dataset(
        self, dataset: OntologyDataset, reference_time: datetime
    ) -> None:
        """Atomically validate and load an OntologyDataset into partitions."""
        _require_tz_aware(reference_time, "reference_time")
        _validate_dataset(dataset)

        partitions: _PartitionMap = {}
        incident_pks: set[str] = set()
        service_pks: set[str] = set()
        action_ids: set[str] = set()

        self._populate_catalog(partitions, dataset)
        self._populate_services_and_runbooks(partitions, service_pks, dataset)
        self._populate_incidents_and_actions(
            partitions, incident_pks, action_ids, dataset
        )

        self._reference_time = reference_time
        self._partitions = partitions
        self._incident_pks = incident_pks
        self._service_pks = service_pks
        self._action_ids = action_ids
        self._action_seq = 0

    def get_incident_context(
        self, incident_id: str, *, as_of: datetime | None = None
    ) -> IncidentContext:
        """Fetch an incident, its _etag, service, SLA, subscribers, and actions."""
        start = time.perf_counter()
        _require_non_empty(incident_id, "incident_id")
        if as_of is not None:
            _require_tz_aware(as_of, "as_of")

        inc_item = self._get_incident_item(incident_id)
        clock = as_of if as_of is not None else self._require_reference_time()
        incident = inc_item.payload
        if clock < incident.opened_at:
            raise ValueError("as_of cannot precede incident.opened_at")

        svc_doc = self._get_service_doc(incident.service_id)
        sla = self._get_sla(svc_doc.service.sla_id)
        customers = self._resolve_customers(svc_doc.subscribed_customer_ids)
        actions = self._actions_in_partition(incident_id)

        elapsed_min = (clock - incident.opened_at).total_seconds() / 60.0
        sla_state = _classify_sla_response(elapsed_min, sla.response_target_min)
        metrics = _make_metrics(
            start,
            ru_charge=_SINGLE_PARTITION_QUERY_RU
            + (_CONTEXT_POINT_READS * _POINT_READ_RU),
            cross_partition=False,
        )
        return IncidentContext(
            incident=incident,
            etag=inc_item.etag,
            service=svc_doc.service,
            sla=sla,
            elapsed_min=elapsed_min,
            sla_response_state=sla_state,
            impacted_customers=customers,
            recent_actions=actions,
            metrics=metrics,
        )

    def list_active_incidents(
        self,
    ) -> tuple[tuple[IncidentRecord, ...], OperationMetrics]:
        """Return non-RESOLVED incidents with _etags ordered by urgency."""
        start = time.perf_counter()
        records: list[IncidentRecord] = []
        for pk in self._incident_pks:
            item = self._get_incident_item(pk)
            if item.payload.status is not IncidentStatus.RESOLVED:
                records.append(IncidentRecord(incident=item.payload, etag=item.etag))

        records.sort(key=lambda r: (r.incident.opened_at, r.incident.incident_id))
        metrics = _make_metrics(
            start,
            ru_charge=_cross_partition_ru(len(self._incident_pks)),
            cross_partition=True,
        )
        return tuple(records), metrics

    def traverse_dependencies(
        self,
        service_id: str,
        *,
        depth: int = DEFAULT_TRAVERSAL_DEPTH,
        direction: TraversalDirection = "both",
    ) -> DependencyTraversal:
        """Walk upstream/downstream dependencies, impacted customers, and incidents."""
        start = time.perf_counter()
        _require_non_empty(service_id, "service_id")
        _require_positive_int(depth, "depth")
        if direction not in _VALID_DIRECTIONS:
            raise ValueError(f"Invalid direction: {direction}")

        root_doc = self._get_service_doc(service_id)
        upstream = (
            self._bfs(service_id, depth, lambda d: d.depends_on)
            if direction in ("upstream", "both")
            else ()
        )
        downstream = (
            self._bfs(service_id, depth, lambda d: d.depended_on_by)
            if direction in ("downstream", "both")
            else ()
        )
        traversed = set(upstream) | set(downstream)

        customer_ids: set[str] = set(root_doc.subscribed_customer_ids)
        for svc_id in traversed:
            customer_ids.update(self._get_service_doc(svc_id).subscribed_customer_ids)
        customers = self._resolve_customers(customer_ids)

        linked = self._incidents_for_services(traversed) if traversed else ()
        hop_reads = (1 + len(traversed)) * _POINT_READ_RU
        incident_scan_ru = (
            _cross_partition_ru(len(self._incident_pks)) if traversed else 0.0
        )
        metrics = _make_metrics(
            start,
            ru_charge=hop_reads + incident_scan_ru,
            cross_partition=bool(traversed),
        )
        return DependencyTraversal(
            root_service_id=service_id,
            upstream_service_ids=upstream,
            downstream_service_ids=downstream,
            impacted_customers=customers,
            linked_incidents=linked,
            metrics=metrics,
        )

    def find_runbooks(
        self,
        service_id: str,
        symptom_query: str,
        *,
        top_k: int = DEFAULT_RUNBOOK_TOP_K,
    ) -> RunbookSearchResult:
        """Rank runbooks in `service_id`'s partition using hybrid similarity."""
        start = time.perf_counter()
        _require_non_empty(service_id, "service_id")
        _require_positive_int(top_k, "top_k")
        self._get_service_doc(service_id)

        query_vec = self._embed_checked(symptom_query)
        partition = self._partitions.get(service_id, {})
        scored: list[RunbookMatch] = []
        for item in partition.values():
            if not isinstance(item.payload, _RunbookDoc):
                continue
            rb_doc = item.payload
            combined, vec_score, lex_score = hybrid_similarity_score(
                symptom_query, rb_doc.search_text, query_vec, rb_doc.embedding
            )
            scored.append(
                RunbookMatch(
                    runbook=rb_doc.runbook,
                    score=combined,
                    vector_score=vec_score,
                    lexical_score=lex_score,
                )
            )

        scored.sort(key=lambda m: (-m.score, m.runbook.runbook_id))
        metrics = _make_metrics(
            start, ru_charge=_SINGLE_PARTITION_QUERY_RU, cross_partition=False
        )
        return RunbookSearchResult(
            service_id=service_id,
            query=symptom_query,
            matches=tuple(scored[:top_k]),
            metrics=metrics,
        )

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
        """Append an immutable AgentAction record to `incident_id`'s partition."""
        start = time.perf_counter()
        _require_non_empty(incident_id, "incident_id")
        _require_non_empty(summary, "summary")
        _require_non_empty(outcome, "outcome")
        _require_non_empty(agent_id, "agent_id")
        if not isinstance(action_type, ActionType):
            raise ValueError("action_type must be an ActionType")
        if executed_at is not None:
            _require_tz_aware(executed_at, "executed_at")

        self._get_incident_item(incident_id)
        timestamp = (
            executed_at if executed_at is not None else self._require_reference_time()
        )
        action_id = self._next_action_id()
        action = AgentAction(
            action_id=action_id,
            incident_id=incident_id,
            agent_id=agent_id,
            action_type=action_type,
            summary=summary,
            outcome=outcome,
            executed_at=timestamp,
        )
        self._action_ids.add(action_id)
        _put(
            self._partitions,
            incident_id,
            f"AgentAction:{action_id}",
            _StoredItem(action),
        )
        metrics = _make_metrics(start, ru_charge=_WRITE_RU, cross_partition=False)
        return action, metrics

    def update_incident_status(
        self,
        incident_id: str,
        new_status: IncidentStatus,
        etag: str,
        *,
        resolved_at: datetime | None = None,
    ) -> tuple[IncidentRecord, OperationMetrics]:
        """Mutate incident status if `_etag == etag`, else raise HTTP 412."""
        start = time.perf_counter()
        _require_non_empty(incident_id, "incident_id")
        _require_non_empty(etag, "etag")
        if not isinstance(new_status, IncidentStatus):
            raise ValueError("new_status must be an IncidentStatus")
        if resolved_at is not None:
            _require_tz_aware(resolved_at, "resolved_at")
            if new_status is not IncidentStatus.RESOLVED:
                raise ValueError(
                    "resolved_at is only valid when new_status is RESOLVED"
                )
        elif new_status is IncidentStatus.RESOLVED:
            raise ValueError("RESOLVED status requires a timezone-aware resolved_at")

        current = self._get_incident_item(incident_id)
        if current.etag != etag:
            raise ConcurrencyConflictError(
                incident_id=incident_id,
                expected_etag=etag,
                actual_etag=current.etag,
            )

        updated = replace(
            current.payload, status=new_status, resolved_at=resolved_at
        )
        next_item: _StoredItem[_StoredPayload] = _StoredItem(
            updated, version=current.version + 1
        )
        _put(self._partitions, incident_id, f"Incident:{incident_id}", next_item)

        metrics = _make_metrics(start, ru_charge=_WRITE_RU, cross_partition=False)
        return IncidentRecord(incident=updated, etag=next_item.etag), metrics

    def query_incidents(
        self,
        *,
        service_id: str | None = None,
        severity: IncidentSeverity | None = None,
        status: IncidentStatus | None = None,
        root_cause: str | None = None,
    ) -> tuple[tuple[Incident, ...], OperationMetrics]:
        """Run a filtered cross-partition scan over all Incident partitions."""
        start = time.perf_counter()
        if service_id is not None:
            _require_non_empty(service_id, "service_id")
        if root_cause is not None:
            _require_non_empty(root_cause, "root_cause")
        if severity is not None and not isinstance(severity, IncidentSeverity):
            raise ValueError("severity must be an IncidentSeverity")
        if status is not None and not isinstance(status, IncidentStatus):
            raise ValueError("status must be an IncidentStatus")

        matches: list[Incident] = []
        for pk in self._incident_pks:
            inc = self._get_incident_item(pk).payload
            if service_id is not None and inc.service_id != service_id:
                continue
            if severity is not None and inc.severity is not severity:
                continue
            if status is not None and inc.status is not status:
                continue
            if root_cause is not None and inc.root_cause != root_cause:
                continue
            matches.append(inc)

        matches.sort(key=lambda inc: inc.incident_id)
        metrics = _make_metrics(
            start,
            ru_charge=_cross_partition_ru(len(self._incident_pks)),
            cross_partition=True,
        )
        return tuple(matches), metrics

    def query_agent_actions(
        self,
        *,
        incident_id: str | None = None,
        action_type: ActionType | None = None,
    ) -> tuple[tuple[AgentAction, ...], OperationMetrics]:
        """Run a filtered action scan (single-partition when incident_id is set)."""
        start = time.perf_counter()
        if action_type is not None and not isinstance(action_type, ActionType):
            raise ValueError("action_type must be an ActionType")

        if incident_id is not None:
            _require_non_empty(incident_id, "incident_id")
            candidates = list(self._actions_in_partition(incident_id))
            ru = _SINGLE_PARTITION_QUERY_RU
            cross_partition = False
        else:
            candidates = [
                action
                for pk in self._incident_pks
                for action in self._actions_in_partition(pk)
            ]
            ru = _cross_partition_ru(len(self._incident_pks))
            cross_partition = True

        if action_type is not None:
            candidates = [a for a in candidates if a.action_type is action_type]
        candidates.sort(key=lambda a: (a.executed_at, a.action_id))
        return tuple(candidates), _make_metrics(start, ru, cross_partition)

    def list_services(self) -> tuple[tuple[Service, ...], OperationMetrics]:
        """Return all registered services ordered by `service_id ASC`."""
        start = time.perf_counter()
        services = sorted(
            (self._get_service_doc(pk).service for pk in self._service_pks),
            key=lambda s: s.service_id,
        )
        metrics = _make_metrics(
            start,
            ru_charge=_cross_partition_ru(len(self._service_pks)),
            cross_partition=True,
        )
        return tuple(services), metrics

    def _populate_catalog(
        self, partitions: _PartitionMap, dataset: OntologyDataset
    ) -> None:
        for customer in dataset.customers:
            _put(
                partitions,
                CATALOG_PARTITION_KEY,
                f"Customer:{customer.customer_id}",
                _StoredItem(customer),
            )
        for sla in dataset.slas:
            _put(
                partitions,
                CATALOG_PARTITION_KEY,
                f"SLA:{sla.sla_id}",
                _StoredItem(sla),
            )

    def _populate_services_and_runbooks(
        self,
        partitions: _PartitionMap,
        service_pks: set[str],
        dataset: OntologyDataset,
    ) -> None:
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

        for service in dataset.services:
            svc_doc = _ServiceDoc(
                service=service,
                depends_on=tuple(sorted(depends_on.get(service.service_id, ()))),
                depended_on_by=tuple(
                    sorted(depended_on_by.get(service.service_id, ()))
                ),
                subscribed_customer_ids=tuple(
                    sorted(subs_by_service.get(service.service_id, ()))
                ),
            )
            _put(
                partitions,
                service.service_id,
                f"Service:{service.service_id}",
                _StoredItem(svc_doc),
            )
            service_pks.add(service.service_id)

        for runbook in dataset.runbooks:
            text = f"{runbook.title}. {runbook.symptoms}"
            rb_doc = _RunbookDoc(
                runbook=runbook,
                search_text=text,
                embedding=self._embed_checked(text),
            )
            _put(
                partitions,
                runbook.service_id,
                f"Runbook:{runbook.runbook_id}",
                _StoredItem(rb_doc),
            )

    def _populate_incidents_and_actions(
        self,
        partitions: _PartitionMap,
        incident_pks: set[str],
        action_ids: set[str],
        dataset: OntologyDataset,
    ) -> None:
        for incident in dataset.incidents:
            _put(
                partitions,
                incident.incident_id,
                f"Incident:{incident.incident_id}",
                _StoredItem(incident, version=1),
            )
            incident_pks.add(incident.incident_id)

        for action in dataset.agent_actions:
            _put(
                partitions,
                action.incident_id,
                f"AgentAction:{action.action_id}",
                _StoredItem(action),
            )
            action_ids.add(action.action_id)

    def _get_incident_item(self, incident_id: str) -> _StoredItem[Incident]:
        item = self._partitions.get(incident_id, {}).get(f"Incident:{incident_id}")
        if item is None or not isinstance(item.payload, Incident):
            raise EntityNotFoundError("Incident", incident_id)
        return _StoredItem(item.payload, version=item.version)

    def _get_service_doc(self, service_id: str) -> _ServiceDoc:
        item = self._partitions.get(service_id, {}).get(f"Service:{service_id}")
        if item is None or not isinstance(item.payload, _ServiceDoc):
            raise EntityNotFoundError("Service", service_id)
        return item.payload

    def _get_sla(self, sla_id: str) -> SLA:
        item = self._partitions.get(CATALOG_PARTITION_KEY, {}).get(f"SLA:{sla_id}")
        if item is None or not isinstance(item.payload, SLA):
            raise EntityNotFoundError("SLA", sla_id)
        return item.payload

    def _get_customer(self, customer_id: str) -> Customer:
        item = self._partitions.get(CATALOG_PARTITION_KEY, {}).get(
            f"Customer:{customer_id}"
        )
        if item is None or not isinstance(item.payload, Customer):
            raise EntityNotFoundError("Customer", customer_id)
        return item.payload

    def _resolve_customers(
        self, customer_ids: Iterable[str]
    ) -> tuple[Customer, ...]:
        return tuple(self._get_customer(cid) for cid in sorted(set(customer_ids)))

    def _actions_in_partition(self, incident_id: str) -> tuple[AgentAction, ...]:
        partition = self._partitions.get(incident_id, {})
        actions = [
            item.payload
            for item in partition.values()
            if isinstance(item.payload, AgentAction)
        ]
        actions.sort(key=lambda a: (a.executed_at, a.action_id))
        return tuple(actions)

    def _incidents_for_services(self, service_ids: set[str]) -> tuple[Incident, ...]:
        incidents = [
            item.payload
            for pk in self._incident_pks
            if (item := self._get_incident_item(pk)).payload.service_id in service_ids
        ]
        incidents.sort(key=lambda inc: inc.incident_id)
        return tuple(incidents)

    def _bfs(
        self,
        start_id: str,
        max_depth: int,
        neighbors: Callable[[_ServiceDoc], tuple[str, ...]],
    ) -> tuple[str, ...]:
        visited: set[str] = set()
        queue: deque[tuple[str, int]] = deque(
            (neighbor, 1) for neighbor in neighbors(self._get_service_doc(start_id))
        )
        while queue:
            node, hop = queue.popleft()
            if node in visited or node == start_id:
                continue
            visited.add(node)
            if hop < max_depth:
                for nxt in neighbors(self._get_service_doc(node)):
                    if nxt not in visited and nxt != start_id:
                        queue.append((nxt, hop + 1))
        return tuple(sorted(visited))

    def _require_reference_time(self) -> datetime:
        if self._reference_time is None:
            raise RuntimeError("Store has no reference_time; call load_dataset() first")
        return self._reference_time

    def _embed_checked(self, text: str) -> tuple[float, ...]:
        vector = self._embedder.embed(text)
        if len(vector) != self._embedding_dim:
            raise ValueError(
                f"Embedder returned {len(vector)} dims, expected "
                f"{self._embedding_dim}"
            )
        if not all(math.isfinite(x) for x in vector):
            raise ValueError("Embedder returned non-finite vector values")
        return vector

    def _next_action_id(self) -> str:
        while True:
            self._action_seq += 1
            candidate = f"act-op-{self._action_seq:03d}"
            if candidate not in self._action_ids:
                return candidate


def _validate_dataset(dataset: OntologyDataset) -> None:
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
        _require_tz_aware(inc.opened_at, f"incident {inc.incident_id} opened_at")
        if inc.resolved_at is not None:
            _require_tz_aware(
                inc.resolved_at, f"incident {inc.incident_id} resolved_at"
            )
    for act in dataset.agent_actions:
        if act.incident_id not in incident_ids:
            raise ValueError(f"AgentAction {act.action_id} references unknown incident")
        _require_tz_aware(act.executed_at, f"action {act.action_id} executed_at")


def _unique_ids(ids: Iterable[str], label: str) -> set[str]:
    seen: set[str] = set()
    for value in ids:
        if value in seen:
            raise ValueError(f"Duplicate {label}: {value}")
        seen.add(value)
    return seen


def _put(
    partitions: _PartitionMap,
    pk: str,
    doc_id: str,
    item: _StoredItem[_StoredPayload],
) -> None:
    partitions.setdefault(pk, {})[doc_id] = item


def _classify_sla_response(elapsed_min: float, target_min: int) -> SlaResponseState:
    if elapsed_min > target_min:
        return SlaResponseState.BREACHED
    if elapsed_min >= target_min * APPROACHING_SLA_RATIO:
        return SlaResponseState.APPROACHING
    return SlaResponseState.WITHIN_TARGET


def _cross_partition_ru(partition_count: int) -> float:
    return round(
        _SINGLE_PARTITION_QUERY_RU + (partition_count * _CROSS_PARTITION_PER_PART_RU),
        2,
    )


def _make_metrics(
    start: float, ru_charge: float, cross_partition: bool
) -> OperationMetrics:
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return OperationMetrics(
        latency_ms=elapsed_ms, ru_charge=ru_charge, cross_partition=cross_partition
    )


def _require_non_empty(value: str, field_name: str) -> None:
    if not value or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")


def _require_tz_aware(value: datetime, field_name: str) -> None:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field_name} must be timezone-aware")


def _require_positive_int(value: int, field_name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{field_name} must be a positive integer")
