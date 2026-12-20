"""Typed MCP tool handlers and JSON serializers over `OntologyStore`."""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable, Mapping
from datetime import datetime
from enum import StrEnum
from typing import Any, TypeVar

from agent_memory.data.models import (
    ActionType,
    IncidentStatus,
    ontology_schema_summary,
    serialize_record,
)
from agent_memory.operational.store import (
    DEFAULT_AGENT_ID,
    DEFAULT_RUNBOOK_TOP_K,
    DEFAULT_TRAVERSAL_DEPTH,
    ConcurrencyConflictError,
    EntityNotFoundError,
    OntologyStore,
    OperationMetrics,
    TraversalDirection,
)

ONTOLOGY_SCHEMA_URI = "ontology://schema"

_HTTP_BAD_REQUEST = 400
_HTTP_NOT_FOUND = 404
_VALID_DIRECTIONS = frozenset({"upstream", "downstream", "both"})
_CONFLICT_RETRY_HINT = (
    "Re-read get_incident_context to fetch the latest etag before retrying."
)

_EnumT = TypeVar("_EnumT", bound=StrEnum)
_FnT = TypeVar("_FnT", bound=Callable[..., dict[str, Any]])


def _tool_boundary(fn: _FnT) -> _FnT:
    """Convert domain errors into structured JSON payloads for LLM recovery."""

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> dict[str, Any]:
        try:
            return fn(*args, **kwargs)
        except ConcurrencyConflictError as exc:
            return {
                "status": "conflict",
                "http_status": exc.status_code,
                "error": "CONCURRENCY_CONFLICT",
                "incident_id": exc.incident_id,
                "expected_etag": exc.expected_etag,
                "actual_etag": exc.actual_etag,
                "message": str(exc),
                "hint": _CONFLICT_RETRY_HINT,
            }
        except EntityNotFoundError as exc:
            return {
                "status": "not_found",
                "http_status": _HTTP_NOT_FOUND,
                "error": "ENTITY_NOT_FOUND",
                "entity_type": exc.entity_type,
                "entity_id": exc.entity_id,
                "message": str(exc),
            }
        except ValueError as exc:
            return _invalid_input_payload(str(exc))

    return wrapper  # type: ignore[return-value]


class OntologyMcpTools:
    """Framework-agnostic MCP tool handlers backed by any `OntologyStore`.

    All public methods return JSON-serializable dictionaries and validate inputs
    at the MCP boundary before calling the underlying store.
    """

    def __init__(self, store: OntologyStore) -> None:
        self._store = store
        self._dispatch_table: dict[str, Callable[..., dict[str, Any]]] = {
            "get_incident_context": self.get_incident_context,
            "list_active_incidents": self.list_active_incidents,
            "traverse_dependencies": self.traverse_dependencies,
            "find_runbooks": self.find_runbooks,
            "log_agent_action": self.log_agent_action,
            "update_incident_status": self.update_incident_status,
        }

    def get_ontology_schema(self) -> dict[str, Any]:
        """Return the canonical `ontology://schema` resource payload."""
        summary = ontology_schema_summary()
        return {
            "uri": ONTOLOGY_SCHEMA_URI,
            **summary,
            "tools": list(self._dispatch_table.keys()),
        }

    @_tool_boundary
    def get_incident_context(
        self, incident_id: str, as_of: str | None = None
    ) -> dict[str, Any]:
        """Return incident details, _etag, service, SLA, customers, and actions."""
        _require_non_empty_str(incident_id, "incident_id")
        parsed_as_of = _parse_optional_iso(as_of, "as_of")
        ctx = self._store.get_incident_context(incident_id, as_of=parsed_as_of)
        return {
            "status": "ok",
            "incident": serialize_record(ctx.incident),
            "etag": ctx.etag,
            "service": serialize_record(ctx.service),
            "sla": serialize_record(ctx.sla),
            "elapsed_min": ctx.elapsed_min,
            "sla_response_state": ctx.sla_response_state.value,
            "impacted_customers": [
                serialize_record(c) for c in ctx.impacted_customers
            ],
            "recent_actions": [serialize_record(a) for a in ctx.recent_actions],
            "metrics": _serialize_metrics(ctx.metrics),
        }

    @_tool_boundary
    def list_active_incidents(self) -> dict[str, Any]:
        """Return all non-RESOLVED incidents with their current _etags."""
        records, metrics = self._store.list_active_incidents()
        return {
            "status": "ok",
            "incidents": [
                {**serialize_record(rec.incident), "etag": rec.etag}
                for rec in records
            ],
            "metrics": _serialize_metrics(metrics),
        }

    @_tool_boundary
    def traverse_dependencies(
        self,
        service_id: str,
        depth: int = DEFAULT_TRAVERSAL_DEPTH,
        direction: TraversalDirection = "both",
    ) -> dict[str, Any]:
        """Walk upstream/downstream service dependencies and linked incidents."""
        _require_non_empty_str(service_id, "service_id")
        _require_positive_int(depth, "depth")
        _require_direction(direction)
        result = self._store.traverse_dependencies(
            service_id, depth=depth, direction=direction
        )
        return {
            "status": "ok",
            "root_service_id": result.root_service_id,
            "upstream_service_ids": list(result.upstream_service_ids),
            "downstream_service_ids": list(result.downstream_service_ids),
            "impacted_customers": [
                serialize_record(c) for c in result.impacted_customers
            ],
            "linked_incidents": [
                serialize_record(inc) for inc in result.linked_incidents
            ],
            "metrics": _serialize_metrics(result.metrics),
        }

    @_tool_boundary
    def find_runbooks(
        self,
        service_id: str,
        symptom_query: str,
        top_k: int = DEFAULT_RUNBOOK_TOP_K,
    ) -> dict[str, Any]:
        """Search a service's runbooks using hybrid vector + lexical scoring."""
        _require_non_empty_str(service_id, "service_id")
        _require_str(symptom_query, "symptom_query")
        _require_positive_int(top_k, "top_k")
        result = self._store.find_runbooks(service_id, symptom_query, top_k=top_k)
        return {
            "status": "ok",
            "service_id": result.service_id,
            "query": result.query,
            "matches": [
                {
                    "runbook": serialize_record(m.runbook),
                    "score": m.score,
                    "vector_score": m.vector_score,
                    "lexical_score": m.lexical_score,
                }
                for m in result.matches
            ],
            "metrics": _serialize_metrics(result.metrics),
        }

    @_tool_boundary
    def log_agent_action(
        self,
        incident_id: str,
        action_type: str,
        summary: str,
        outcome: str,
        agent_id: str = DEFAULT_AGENT_ID,
        executed_at: str | None = None,
    ) -> dict[str, Any]:
        """Append an immutable episodic AgentAction record to an incident."""
        _require_non_empty_str(incident_id, "incident_id")
        _require_non_empty_str(summary, "summary")
        _require_non_empty_str(outcome, "outcome")
        _require_non_empty_str(agent_id, "agent_id")
        parsed_type = _parse_enum(action_type, ActionType, "action_type")
        parsed_time = _parse_optional_iso(executed_at, "executed_at")
        action, metrics = self._store.log_agent_action(
            incident_id,
            parsed_type,
            summary,
            outcome,
            agent_id=agent_id,
            executed_at=parsed_time,
        )
        return {
            "status": "ok",
            "action": serialize_record(action),
            "metrics": _serialize_metrics(metrics),
        }

    @_tool_boundary
    def update_incident_status(
        self,
        incident_id: str,
        new_status: str,
        etag: str,
        resolved_at: str | None = None,
    ) -> dict[str, Any]:
        """Mutate an incident's status using optimistic _etag concurrency."""
        _require_non_empty_str(incident_id, "incident_id")
        _require_non_empty_str(etag, "etag")
        parsed_status = _parse_enum(new_status, IncidentStatus, "new_status")
        parsed_resolved = _parse_optional_iso(resolved_at, "resolved_at")
        if parsed_status is IncidentStatus.RESOLVED and parsed_resolved is None:
            raise ValueError("RESOLVED status requires a timezone-aware resolved_at")
        if parsed_status is not IncidentStatus.RESOLVED and parsed_resolved is not None:
            raise ValueError("resolved_at is only valid when new_status is RESOLVED")

        record, metrics = self._store.update_incident_status(
            incident_id,
            parsed_status,
            etag,
            resolved_at=parsed_resolved,
        )
        return {
            "status": "ok",
            "incident": serialize_record(record.incident),
            "etag": record.etag,
            "metrics": _serialize_metrics(metrics),
        }

    def dispatch(
        self, tool_name: str, arguments: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        """Invoke a registered tool by name with validated keyword arguments."""
        if not isinstance(tool_name, str):
            return _invalid_input_payload("tool_name must be a string")
        handler = self._dispatch_table.get(tool_name)
        if handler is None:
            return {
                "status": "invalid_input",
                "http_status": _HTTP_BAD_REQUEST,
                "error": "UNKNOWN_TOOL",
                "message": f"Unknown tool: {tool_name}",
            }
        if arguments is not None and not isinstance(arguments, Mapping):
            return _invalid_input_payload("arguments must be a mapping")
        raw_args = {} if arguments is None else dict(arguments)
        try:
            bound = inspect.signature(handler).bind(**raw_args)
        except TypeError as exc:
            return _invalid_input_payload(f"Invalid arguments for {tool_name}: {exc}")
        return handler(*bound.args, **bound.kwargs)


def _invalid_input_payload(message: str) -> dict[str, Any]:
    return {
        "status": "invalid_input",
        "http_status": _HTTP_BAD_REQUEST,
        "error": "INVALID_INPUT",
        "message": message,
    }


def _serialize_metrics(metrics: OperationMetrics) -> dict[str, Any]:
    return {
        "latency_ms": metrics.latency_ms,
        "ru_charge": metrics.ru_charge,
        "cross_partition": metrics.cross_partition,
    }


def _require_str(value: Any, field_name: str) -> None:
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string")


def _require_non_empty_str(value: Any, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")


def _require_positive_int(value: Any, field_name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{field_name} must be a positive integer")


def _require_direction(value: Any) -> None:
    if not isinstance(value, str) or value not in _VALID_DIRECTIONS:
        allowed = ", ".join(sorted(_VALID_DIRECTIONS))
        raise ValueError(f"direction must be one of: {allowed}")


def _parse_enum(value: Any, enum_cls: type[_EnumT], field_name: str) -> _EnumT:
    if not isinstance(value, str):
        allowed = ", ".join(e.value for e in enum_cls)
        raise ValueError(f"{field_name} must be one of: {allowed}")
    try:
        return enum_cls(value)
    except ValueError as exc:
        allowed = ", ".join(e.value for e in enum_cls)
        raise ValueError(
            f"Invalid {field_name} '{value}'; allowed values: {allowed}"
        ) from exc


def _parse_optional_iso(value: Any, field_name: str) -> datetime | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty ISO-8601 timestamp string")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(
            f"Invalid ISO-8601 timestamp for {field_name}: {value}"
        ) from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{field_name} must include a timezone offset (e.g. Z)")
    return parsed
