"""Azure Cosmos DB NoSQL adapter implementing `OntologyStore` over `/pk`."""

from __future__ import annotations

import math
import time
import uuid
from collections import deque
from collections.abc import Callable, Iterable, Mapping
from dataclasses import replace
from datetime import datetime
from typing import Any, Protocol

from agent_memory.data.models import (
    ActionType,
    AgentAction,
    Customer,
    Incident,
    IncidentSeverity,
    IncidentStatus,
    OntologyDataset,
    Service,
)
from agent_memory.operational.store.cosmos_documents import (
    META_REF_TIME_ID,
    build_dataset_documents,
    parse_action,
    parse_customer,
    parse_incident,
    parse_runbook,
    parse_service,
    parse_sla,
    serialize_action_doc,
    serialize_incident_doc,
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
from agent_memory.operational.store.validation import (
    CATALOG_PARTITION_KEY,
    VALID_TRAVERSAL_DIRECTIONS,
    classify_sla_response,
    embed_checked,
    make_metrics,
    require_non_empty,
    require_positive_int,
    require_tz_aware,
    validate_dataset,
)

DEFAULT_COSMOS_DATABASE = "agent_memory"
DEFAULT_COSMOS_CONTAINER = "ontology"

_REQUEST_CHARGE_HEADER = "x-ms-request-charge"
_HTTP_NOT_FOUND = 404
_HTTP_PRECONDITION_FAILED = 412
_FALLBACK_MATCH_CONDITION = object()

ResponseHook = Callable[[Mapping[str, Any], Any], None]


class CosmosContainerProtocol(Protocol):
    """Minimal subset of `azure.cosmos.ContainerProxy` used by `AzureCosmosStore`."""

    def upsert_item(self, body: dict[str, Any]) -> dict[str, Any]:
        """Insert or replace a JSON document."""
        ...

    def read_item(self, item: str, partition_key: str) -> dict[str, Any]:
        """Point-read a single document by `(id, pk)`."""
        ...

    def replace_item(
        self,
        item: str,
        body: dict[str, Any],
        *,
        etag: str,
        match_condition: Any,
    ) -> dict[str, Any]:
        """Conditionally replace a document enforcing optimistic `_etag` check."""
        ...

    def delete_item(self, item: str, partition_key: str) -> None:
        """Delete a single document by `(id, pk)`."""
        ...

    def query_items(
        self,
        query: str,
        parameters: list[dict[str, Any]] | None = None,
        partition_key: str | None = None,
        enable_cross_partition_query: bool | None = None,
        response_hook: ResponseHook | None = None,
    ) -> Iterable[dict[str, Any]]:
        """Execute a parameterized NoSQL SQL query."""
        ...


class AzureCosmosStore:
    """Azure Cosmos DB NoSQL backend implementing `OntologyStore`.

    Uses single-container polymorphic partitioning (`/pk`):
    - `pk = incident_id`: `Incident` + its `AgentAction` documents
    - `pk = service_id`: denormalized `Service` + embedded `Runbook` documents
    - `pk = "catalog"`: `Customer`, `SLA`, and `Metadata` documents
    """

    def __init__(
        self,
        container: CosmosContainerProtocol,
        *,
        embedder: EmbeddingProvider | None = None,
        match_condition: Any | None = None,
    ) -> None:
        self._container = container
        self._embedder: EmbeddingProvider = (
            embedder if embedder is not None else DeterministicHashEmbedder()
        )
        require_positive_int(self._embedder.dimensions, "embedder.dimensions")
        self._embedding_dim = self._embedder.dimensions
        self._match_condition = (
            match_condition
            if match_condition is not None
            else _default_match_condition()
        )
        self._reference_time: datetime | None = None

    @classmethod
    def from_connection(
        cls,
        endpoint: str,
        key: str,
        *,
        database_name: str = DEFAULT_COSMOS_DATABASE,
        container_name: str = DEFAULT_COSMOS_CONTAINER,
        embedder: EmbeddingProvider | None = None,
        connection_verify: bool = True,
    ) -> AzureCosmosStore:
        """Connect to Azure Cosmos DB or the local Emulator and ensure `/pk`."""
        require_non_empty(endpoint, "endpoint")
        require_non_empty(key, "key")
        require_non_empty(database_name, "database_name")
        require_non_empty(container_name, "container_name")

        cosmos_client_cls, partition_key_cls, match_if_not_modified = (
            _load_azure_cosmos_sdk()
        )
        client = cosmos_client_cls(
            endpoint, credential=key, connection_verify=connection_verify
        )
        database = client.create_database_if_not_exists(id=database_name)
        container = database.create_container_if_not_exists(
            id=container_name, partition_key=partition_key_cls(path="/pk")
        )
        return cls(
            container,
            embedder=embedder,
            match_condition=match_if_not_modified,
        )

    def load_dataset(
        self, dataset: OntologyDataset, reference_time: datetime
    ) -> None:
        """Validate, serialize, and load an OntologyDataset into Cosmos DB."""
        require_tz_aware(reference_time, "reference_time")
        validate_dataset(dataset)
        documents = build_dataset_documents(
            dataset,
            reference_time,
            lambda text: embed_checked(self._embedder, self._embedding_dim, text),
        )

        existing = list(
            self._container.query_items(
                "SELECT c.id, c.pk FROM c", enable_cross_partition_query=True
            )
        )
        for doc in existing:
            self._container.delete_item(item=doc["id"], partition_key=doc["pk"])
        for doc in documents:
            self._container.upsert_item(doc)

        self._reference_time = reference_time

    def get_incident_context(
        self, incident_id: str, *, as_of: datetime | None = None
    ) -> IncidentContext:
        """Point-read incident, service, SLA, subscribers, and partition actions."""
        start = time.perf_counter()
        require_non_empty(incident_id, "incident_id")
        if as_of is not None:
            require_tz_aware(as_of, "as_of")

        inc_doc, ru = self._read_item(
            f"Incident:{incident_id}", incident_id, "Incident", incident_id
        )
        if as_of is not None:
            clock, meta_ru = as_of, 0.0
        else:
            clock, meta_ru = self._get_reference_time()
        incident = parse_incident(inc_doc)
        if clock < incident.opened_at:
            raise ValueError("as_of cannot precede incident.opened_at")

        svc_doc, svc_ru = self._read_item(
            f"Service:{incident.service_id}",
            incident.service_id,
            "Service",
            incident.service_id,
        )
        sla_doc, sla_ru = self._read_item(
            f"SLA:{svc_doc['sla_id']}",
            CATALOG_PARTITION_KEY,
            "SLA",
            svc_doc["sla_id"],
        )
        customers, cust_ru = self._read_customers(svc_doc["subscribed_customer_ids"])
        actions, act_ru = self._query_partition_actions(incident_id)

        sla = parse_sla(sla_doc)
        elapsed_min = (clock - incident.opened_at).total_seconds() / 60.0
        sla_state = classify_sla_response(elapsed_min, sla.response_target_min)
        total_ru = ru + meta_ru + svc_ru + sla_ru + cust_ru + act_ru
        return IncidentContext(
            incident=incident,
            etag=str(inc_doc["_etag"]),
            service=parse_service(svc_doc),
            sla=sla,
            elapsed_min=elapsed_min,
            sla_response_state=sla_state,
            impacted_customers=customers,
            recent_actions=actions,
            metrics=make_metrics(start, total_ru, cross_partition=False),
        )

    def list_active_incidents(
        self,
    ) -> tuple[tuple[IncidentRecord, ...], OperationMetrics]:
        """Query non-RESOLVED incidents across partitions, ordered by urgency."""
        start = time.perf_counter()
        docs, ru = self._query_items(
            "SELECT * FROM c WHERE c.entity_type = @etype AND c.status != @status",
            parameters=[
                {"name": "@etype", "value": "Incident"},
                {"name": "@status", "value": IncidentStatus.RESOLVED.value},
            ],
            cross_partition=True,
        )
        records = [
            IncidentRecord(incident=parse_incident(d), etag=str(d["_etag"]))
            for d in docs
        ]
        records.sort(key=lambda r: (r.incident.opened_at, r.incident.incident_id))
        return tuple(records), make_metrics(start, ru, cross_partition=True)

    def traverse_dependencies(
        self,
        service_id: str,
        *,
        depth: int = DEFAULT_TRAVERSAL_DEPTH,
        direction: TraversalDirection = "both",
    ) -> DependencyTraversal:
        """Walk denormalized service edges via BFS and fetch linked incidents."""
        start = time.perf_counter()
        require_non_empty(service_id, "service_id")
        require_positive_int(depth, "depth")
        if direction not in VALID_TRAVERSAL_DIRECTIONS:
            raise ValueError(f"Invalid direction: {direction}")

        service_cache: dict[str, dict[str, Any]] = {}
        root_doc, total_ru = self._read_service_cached(service_id, service_cache)

        upstream: tuple[str, ...] = ()
        if direction in ("upstream", "both"):
            upstream, up_ru = self._bfs(service_id, depth, "depends_on", service_cache)
            total_ru += up_ru
        downstream: tuple[str, ...] = ()
        if direction in ("downstream", "both"):
            downstream, down_ru = self._bfs(
                service_id, depth, "depended_on_by", service_cache
            )
            total_ru += down_ru

        traversed = set(upstream) | set(downstream)
        customer_ids: set[str] = set(root_doc["subscribed_customer_ids"])
        for svc_id in traversed:
            doc, ru = self._read_service_cached(svc_id, service_cache)
            total_ru += ru
            customer_ids.update(doc["subscribed_customer_ids"])
        customers, cust_ru = self._read_customers(customer_ids)
        total_ru += cust_ru

        linked: tuple[Incident, ...] = ()
        if traversed:
            inc_docs, inc_ru = self._query_items(
                "SELECT * FROM c WHERE c.entity_type = @etype "
                "AND ARRAY_CONTAINS(@service_ids, c.service_id)",
                parameters=[
                    {"name": "@etype", "value": "Incident"},
                    {"name": "@service_ids", "value": sorted(traversed)},
                ],
                cross_partition=True,
            )
            total_ru += inc_ru
            linked = tuple(
                sorted(
                    (parse_incident(d) for d in inc_docs),
                    key=lambda inc: inc.incident_id,
                )
            )

        return DependencyTraversal(
            root_service_id=service_id,
            upstream_service_ids=upstream,
            downstream_service_ids=downstream,
            impacted_customers=customers,
            linked_incidents=linked,
            metrics=make_metrics(start, total_ru, cross_partition=bool(traversed)),
        )

    def find_runbooks(
        self,
        service_id: str,
        symptom_query: str,
        *,
        top_k: int = DEFAULT_RUNBOOK_TOP_K,
    ) -> RunbookSearchResult:
        """Rank runbooks inside `service_id`'s partition using hybrid scoring."""
        start = time.perf_counter()
        require_non_empty(service_id, "service_id")
        require_positive_int(top_k, "top_k")
        _, svc_ru = self._read_item(
            f"Service:{service_id}", service_id, "Service", service_id
        )

        query_vec = embed_checked(self._embedder, self._embedding_dim, symptom_query)
        docs, query_ru = self._query_items(
            "SELECT * FROM c WHERE c.entity_type = @etype",
            parameters=[{"name": "@etype", "value": "Runbook"}],
            partition_key=service_id,
        )
        scored: list[RunbookMatch] = []
        for doc in docs:
            combined, vec_score, lex_score = hybrid_similarity_score(
                symptom_query, doc["search_text"], query_vec, doc["embedding"]
            )
            scored.append(
                RunbookMatch(
                    runbook=parse_runbook(doc),
                    score=combined,
                    vector_score=vec_score,
                    lexical_score=lex_score,
                )
            )
        scored.sort(key=lambda m: (-m.score, m.runbook.runbook_id))
        return RunbookSearchResult(
            service_id=service_id,
            query=symptom_query,
            matches=tuple(scored[:top_k]),
            metrics=make_metrics(start, svc_ru + query_ru, cross_partition=False),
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
        """Append an immutable AgentAction document to `incident_id`'s partition."""
        start = time.perf_counter()
        require_non_empty(incident_id, "incident_id")
        require_non_empty(summary, "summary")
        require_non_empty(outcome, "outcome")
        require_non_empty(agent_id, "agent_id")
        if not isinstance(action_type, ActionType):
            raise ValueError("action_type must be an ActionType")
        if executed_at is not None:
            require_tz_aware(executed_at, "executed_at")

        _, read_ru = self._read_item(
            f"Incident:{incident_id}", incident_id, "Incident", incident_id
        )
        if executed_at is not None:
            timestamp, meta_ru = executed_at, 0.0
        else:
            timestamp, meta_ru = self._get_reference_time()

        action = AgentAction(
            action_id=f"act-op-{uuid.uuid4().hex[:12]}",
            incident_id=incident_id,
            agent_id=agent_id,
            action_type=action_type,
            summary=summary,
            outcome=outcome,
            executed_at=timestamp,
        )
        self._container.upsert_item(serialize_action_doc(action))
        write_ru = self._last_ru()
        metrics = make_metrics(
            start, read_ru + meta_ru + write_ru, cross_partition=False
        )
        return action, metrics

    def update_incident_status(
        self,
        incident_id: str,
        new_status: IncidentStatus,
        etag: str,
        *,
        resolved_at: datetime | None = None,
    ) -> tuple[IncidentRecord, OperationMetrics]:
        """Conditionally replace an Incident with `If-Match: etag` (HTTP 412)."""
        start = time.perf_counter()
        require_non_empty(incident_id, "incident_id")
        require_non_empty(etag, "etag")
        if not isinstance(new_status, IncidentStatus):
            raise ValueError("new_status must be an IncidentStatus")
        if resolved_at is not None:
            require_tz_aware(resolved_at, "resolved_at")
            if new_status is not IncidentStatus.RESOLVED:
                raise ValueError(
                    "resolved_at is only valid when new_status is RESOLVED"
                )
        elif new_status is IncidentStatus.RESOLVED:
            raise ValueError("RESOLVED status requires a timezone-aware resolved_at")

        current_doc, read_ru = self._read_item(
            f"Incident:{incident_id}", incident_id, "Incident", incident_id
        )
        existing = parse_incident(current_doc)
        updated = replace(existing, status=new_status, resolved_at=resolved_at)
        body = serialize_incident_doc(updated)
        try:
            replaced = self._container.replace_item(
                item=body["id"],
                body=body,
                etag=etag,
                match_condition=self._match_condition,
            )
        except Exception as exc:
            if _is_http_status(exc, _HTTP_PRECONDITION_FAILED):
                raise ConcurrencyConflictError(
                    incident_id=incident_id, expected_etag=etag
                ) from exc
            if _is_http_status(exc, _HTTP_NOT_FOUND):
                raise EntityNotFoundError("Incident", incident_id) from exc
            raise

        write_ru = self._last_ru()
        metrics = make_metrics(start, read_ru + write_ru, cross_partition=False)
        return IncidentRecord(incident=updated, etag=str(replaced["_etag"])), metrics

    def query_incidents(
        self,
        *,
        service_id: str | None = None,
        severity: IncidentSeverity | None = None,
        status: IncidentStatus | None = None,
        root_cause: str | None = None,
    ) -> tuple[tuple[Incident, ...], OperationMetrics]:
        """Run a filtered cross-partition incident scan ordered by `incident_id`."""
        start = time.perf_counter()
        clauses = ["c.entity_type = @etype"]
        params: list[dict[str, Any]] = [{"name": "@etype", "value": "Incident"}]
        if service_id is not None:
            require_non_empty(service_id, "service_id")
            clauses.append("c.service_id = @service_id")
            params.append({"name": "@service_id", "value": service_id})
        if severity is not None:
            if not isinstance(severity, IncidentSeverity):
                raise ValueError("severity must be an IncidentSeverity")
            clauses.append("c.severity = @severity")
            params.append({"name": "@severity", "value": severity.value})
        if status is not None:
            if not isinstance(status, IncidentStatus):
                raise ValueError("status must be an IncidentStatus")
            clauses.append("c.status = @status")
            params.append({"name": "@status", "value": status.value})
        if root_cause is not None:
            require_non_empty(root_cause, "root_cause")
            clauses.append("c.root_cause = @root_cause")
            params.append({"name": "@root_cause", "value": root_cause})

        docs, ru = self._query_items(
            f"SELECT * FROM c WHERE {' AND '.join(clauses)}",
            parameters=params,
            cross_partition=True,
        )
        incidents = sorted(
            (parse_incident(d) for d in docs), key=lambda inc: inc.incident_id
        )
        return tuple(incidents), make_metrics(start, ru, cross_partition=True)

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

        clauses = ["c.entity_type = @etype"]
        params: list[dict[str, Any]] = [{"name": "@etype", "value": "AgentAction"}]
        if action_type is not None:
            clauses.append("c.action_type = @action_type")
            params.append({"name": "@action_type", "value": action_type.value})

        cross_partition = incident_id is None
        if incident_id is not None:
            require_non_empty(incident_id, "incident_id")
        docs, ru = self._query_items(
            f"SELECT * FROM c WHERE {' AND '.join(clauses)}",
            parameters=params,
            partition_key=incident_id,
            cross_partition=cross_partition,
        )
        actions = sorted(
            (parse_action(d) for d in docs),
            key=lambda a: (a.executed_at, a.action_id),
        )
        return tuple(actions), make_metrics(start, ru, cross_partition=cross_partition)

    def list_services(self) -> tuple[tuple[Service, ...], OperationMetrics]:
        """Return all registered services ordered by `service_id ASC`."""
        start = time.perf_counter()
        docs, ru = self._query_items(
            "SELECT * FROM c WHERE c.entity_type = @etype",
            parameters=[{"name": "@etype", "value": "Service"}],
            cross_partition=True,
        )
        services = sorted(
            (parse_service(d) for d in docs), key=lambda s: s.service_id
        )
        return tuple(services), make_metrics(start, ru, cross_partition=True)

    def _read_item(
        self, doc_id: str, pk: str, entity_type: str, entity_id: str
    ) -> tuple[dict[str, Any], float]:
        try:
            doc = self._container.read_item(item=doc_id, partition_key=pk)
        except Exception as exc:
            if _is_http_status(exc, _HTTP_NOT_FOUND):
                raise EntityNotFoundError(entity_type, entity_id) from exc
            raise
        return doc, self._last_ru()

    def _query_items(
        self,
        query: str,
        *,
        parameters: list[dict[str, Any]] | None = None,
        partition_key: str | None = None,
        cross_partition: bool = False,
    ) -> tuple[list[dict[str, Any]], float]:
        # Sum x-ms-request-charge across all HTTP pages via response_hook.
        hook_charges: list[float] = []

        def _capture_ru(headers: Mapping[str, Any], _body: Any) -> None:
            hook_charges.append(_extract_ru_charge(headers))

        if cross_partition:
            items = list(
                self._container.query_items(
                    query,
                    parameters=parameters,
                    enable_cross_partition_query=True,
                    response_hook=_capture_ru,
                )
            )
        else:
            items = list(
                self._container.query_items(
                    query,
                    parameters=parameters,
                    partition_key=partition_key,
                    response_hook=_capture_ru,
                )
            )
        ru = sum(hook_charges) if hook_charges else self._last_ru()
        return items, ru

    def _read_service_cached(
        self, service_id: str, cache: dict[str, dict[str, Any]]
    ) -> tuple[dict[str, Any], float]:
        if service_id in cache:
            return cache[service_id], 0.0
        doc, ru = self._read_item(
            f"Service:{service_id}", service_id, "Service", service_id
        )
        cache[service_id] = doc
        return doc, ru

    def _read_customers(
        self, customer_ids: Iterable[str]
    ) -> tuple[tuple[Customer, ...], float]:
        customers: list[Customer] = []
        total_ru = 0.0
        for cid in sorted(set(customer_ids)):
            doc, ru = self._read_item(
                f"Customer:{cid}", CATALOG_PARTITION_KEY, "Customer", cid
            )
            total_ru += ru
            customers.append(parse_customer(doc))
        return tuple(customers), total_ru

    def _query_partition_actions(
        self, incident_id: str
    ) -> tuple[tuple[AgentAction, ...], float]:
        docs, ru = self._query_items(
            "SELECT * FROM c WHERE c.entity_type = @etype",
            parameters=[{"name": "@etype", "value": "AgentAction"}],
            partition_key=incident_id,
        )
        actions = sorted(
            (parse_action(d) for d in docs),
            key=lambda a: (a.executed_at, a.action_id),
        )
        return tuple(actions), ru

    def _bfs(
        self,
        start_id: str,
        max_depth: int,
        edge_field: str,
        cache: dict[str, dict[str, Any]],
    ) -> tuple[tuple[str, ...], float]:
        visited: set[str] = set()
        total_ru = 0.0
        root_doc, ru = self._read_service_cached(start_id, cache)
        total_ru += ru
        queue: deque[tuple[str, int]] = deque(
            (neighbor, 1) for neighbor in root_doc[edge_field]
        )
        while queue:
            node, hop = queue.popleft()
            if node in visited or node == start_id:
                continue
            visited.add(node)
            if hop < max_depth:
                node_doc, node_ru = self._read_service_cached(node, cache)
                total_ru += node_ru
                for nxt in node_doc[edge_field]:
                    if nxt not in visited and nxt != start_id:
                        queue.append((nxt, hop + 1))
        return tuple(sorted(visited)), total_ru

    def _get_reference_time(self) -> tuple[datetime, float]:
        if self._reference_time is not None:
            return self._reference_time, 0.0
        try:
            meta, ru = self._read_item(
                META_REF_TIME_ID,
                CATALOG_PARTITION_KEY,
                "Metadata",
                "reference_time",
            )
        except EntityNotFoundError as exc:
            raise RuntimeError(
                "Store has no reference_time; call load_dataset() first"
            ) from exc
        parsed = datetime.fromisoformat(meta["value"])
        require_tz_aware(parsed, "reference_time")
        self._reference_time = parsed
        return parsed, ru

    def _last_ru(self) -> float:
        conn = getattr(self._container, "client_connection", None)
        headers = getattr(conn, "last_response_headers", None)
        if not isinstance(headers, Mapping):
            return 0.0
        return _extract_ru_charge(headers)


def _extract_ru_charge(headers: Mapping[str, Any]) -> float:
    raw = headers.get(_REQUEST_CHARGE_HEADER)
    if raw is None:
        for key, value in headers.items():
            if isinstance(key, str) and key.lower() == _REQUEST_CHARGE_HEADER:
                raw = value
                break
    try:
        charge = float(raw) if raw is not None else 0.0
    except (TypeError, ValueError):
        return 0.0
    return charge if math.isfinite(charge) and charge >= 0.0 else 0.0


def _default_match_condition() -> Any:
    try:
        from azure.core import MatchConditions  # type: ignore[import-not-found]
    except ImportError:
        return _FALLBACK_MATCH_CONDITION
    return MatchConditions.IfNotModified


def _load_azure_cosmos_sdk() -> tuple[Any, Any, Any]:
    try:
        from azure.core import MatchConditions  # type: ignore[import-not-found]
        from azure.cosmos import (  # type: ignore[import-not-found]
            CosmosClient,
            PartitionKey,
        )
    except ImportError as exc:
        raise RuntimeError(
            "azure-cosmos is required for live Cosmos DB connections; "
            "install it with `pip install azure-cosmos`."
        ) from exc
    return CosmosClient, PartitionKey, MatchConditions.IfNotModified


def _is_http_status(exc: Exception, status_code: int) -> bool:
    return getattr(exc, "status_code", None) == status_code
