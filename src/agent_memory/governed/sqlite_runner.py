"""End-to-end skeleton for the SQLite GovernedRunner (Medallion layers in TODOs)."""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from datetime import datetime
from typing import Any

from agent_memory.data.models import OntologyDataset
from agent_memory.governed.protocol import QueryResult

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
        """Validate inputs and load an OntologyDataset into Bronze, Silver, and Gold."""
        if reference_time.tzinfo is None:
            raise ValueError("reference_time must be timezone-aware")
        # TODO: ingest Bronze raw JSON and typed/deduplicated Silver tables.
        # TODO: create certified Gold analytical views.
        _ = dataset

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
