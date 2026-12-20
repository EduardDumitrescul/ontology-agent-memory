"""End-to-end skeleton for the SQLite GovernedRunner (Medallion layers in TODOs)."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Sequence
from dataclasses import fields
from datetime import datetime
from typing import Any, get_type_hints

from agent_memory.data.models import (
    SLA,
    AgentAction,
    Customer,
    Incident,
    OntologyDataset,
    Runbook,
    Service,
    ServiceDependency,
    Subscription,
    serialize_record,
)
from agent_memory.governed.protocol import QueryResult
from agent_memory.governed.sql_views import GOLD_VIEW_DEFINITIONS

_TABLE_SPECS: tuple[tuple[str, type[Any]], ...] = (
    ("customers", Customer),
    ("slas", SLA),
    ("services", Service),
    ("subscriptions", Subscription),
    ("service_dependencies", ServiceDependency),
    ("runbooks", Runbook),
    ("incidents", Incident),
    ("agent_actions", AgentAction),
)

_ALLOWED_READ_ACTIONS = frozenset(
    {
        sqlite3.SQLITE_SELECT,
        sqlite3.SQLITE_READ,
        sqlite3.SQLITE_FUNCTION,
        sqlite3.SQLITE_RECURSIVE,
    }
)


def _read_only_authorizer(action: int, *_args: str | None) -> int:
    """Permit only read-only SQLite operations during query execution."""
    return sqlite3.SQLITE_OK if action in _ALLOWED_READ_ACTIONS else sqlite3.SQLITE_DENY


class SqliteGovernedRunner:
    """In-memory or file-backed SQLite runner implementing GovernedRunner."""

    def __init__(self, database_path: str = ":memory:") -> None:
        self._conn = sqlite3.connect(database_path)

    def __enter__(self) -> SqliteGovernedRunner:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self._conn.close()

    def load_dataset(self, dataset: OntologyDataset, reference_time: datetime) -> None:
        """Ingest an OntologyDataset into Bronze and typed, deduplicated Silver."""
        if reference_time.tzinfo is None:
            raise ValueError("reference_time must be timezone-aware")
        _validate_unique_sla_tiers(dataset)

        with self._conn:
            self._reset_schema()
            self._load_bronze(dataset)
            self._build_silver(reference_time)
            self._build_gold_views()

    def query(self, sql: str, params: Sequence[Any] = ()) -> QueryResult:
        """Execute a single read-only SQL query and return an immutable QueryResult."""
        stripped = sql.strip()
        if not stripped:
            raise ValueError("SQL query must be non-empty")

        self._conn.set_authorizer(_read_only_authorizer)
        try:
            cursor = self._conn.execute(stripped, tuple(params))
            columns = tuple(col[0] for col in (cursor.description or ()))
            rows = tuple(tuple(row) for row in cursor.fetchall())
            return QueryResult(columns=columns, rows=rows, sql=stripped)
        except sqlite3.DatabaseError as exc:
            msg = str(exc).lower()
            if "not authorized" in msg:
                raise ValueError(f"Only read-only queries are allowed: {exc}") from exc
            if "one statement at a time" in msg:
                raise ValueError("Only a single SQL statement is allowed") from exc
            raise
        finally:
            self._conn.set_authorizer(None)

    def list_tables(self) -> tuple[str, ...]:
        """Return sorted names of all tables and views in the SQLite database."""
        cursor = self._conn.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%' "
            "ORDER BY name ASC"
        )
        return tuple(row[0] for row in cursor.fetchall())

    def _reset_schema(self) -> None:
        for view_name, _ in GOLD_VIEW_DEFINITIONS:
            self._conn.execute(f"DROP VIEW IF EXISTS {view_name}")
        for name, _ in _TABLE_SPECS:
            self._conn.execute(f"DROP TABLE IF EXISTS silver_{name}")
            self._conn.execute(f"DROP TABLE IF EXISTS bronze_{name}")
        self._conn.execute("DROP TABLE IF EXISTS silver_metadata")

    def _load_bronze(self, dataset: OntologyDataset) -> None:
        """Store raw JSON payloads per entity collection for replay and audit."""
        for name, _ in _TABLE_SPECS:
            self._conn.execute(f"CREATE TABLE bronze_{name} (raw_json TEXT NOT NULL)")
            records = getattr(dataset, name)
            self._conn.executemany(
                f"INSERT INTO bronze_{name} (raw_json) VALUES (?)",
                ((json.dumps(serialize_record(item)),) for item in records),
            )

    def _build_silver(self, reference_time: datetime) -> None:
        """Materialize metadata and typed, deduplicated Silver ontology tables."""
        self._conn.execute(
            "CREATE TABLE silver_metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
        )
        self._conn.execute(
            "INSERT INTO silver_metadata (key, value) VALUES (?, ?)",
            ("reference_time", reference_time.isoformat()),
        )
        for name, model_cls in _TABLE_SPECS:
            self._build_silver_table(name, model_cls)

    def _build_silver_table(self, name: str, model_cls: type[Any]) -> None:
        """Create and populate one typed Silver table, deduplicating identical rows."""
        hints = get_type_hints(model_cls)
        cols = tuple(f.name for f in fields(model_cls))
        col_defs = ", ".join(
            f"{col} {'INTEGER' if hints.get(col) is int else 'TEXT'}" for col in cols
        )
        self._conn.execute(f"CREATE TABLE silver_{name} ({col_defs})")

        raw_rows = self._conn.execute(f"SELECT raw_json FROM bronze_{name}").fetchall()
        seen: set[tuple[Any, ...]] = set()
        parsed_rows: list[tuple[Any, ...]] = []
        for (raw_json,) in raw_rows:
            record = json.loads(raw_json)
            row = tuple(record[col] for col in cols)
            if row not in seen:
                seen.add(row)
                parsed_rows.append(row)

        placeholders = ", ".join("?" for _ in cols)
        self._conn.executemany(
            f"INSERT INTO silver_{name} ({', '.join(cols)}) VALUES ({placeholders})",
            parsed_rows,
        )

    def _build_gold_views(self) -> None:
        for _, ddl in GOLD_VIEW_DEFINITIONS:
            self._conn.execute(ddl)


def _validate_unique_sla_tiers(dataset: OntologyDataset) -> None:
    """Prevent join fan-out in tier-level SLA views by enforcing 1 SLA per tier."""
    seen: set[str] = set()
    for sla in dataset.slas:
        if sla.tier.value in seen:
            raise ValueError(f"Duplicate SLA definition for tier: {sla.tier.value}")
        seen.add(sla.tier.value)
