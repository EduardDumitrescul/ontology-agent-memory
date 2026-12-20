"""Protocol and immutable query result types for Governed Memory runners."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True, slots=True)
class QueryResult:
    """Immutable tabular result returned by a GovernedRunner query."""

    columns: tuple[str, ...]
    rows: tuple[tuple[Any, ...], ...]
    sql: str

    def as_dicts(self) -> list[dict[str, Any]]:
        """Convert rows into a list of column-keyed dictionaries."""
        return [dict(zip(self.columns, row, strict=True)) for row in self.rows]


class GovernedRunner(Protocol):
    """Contract shared by local SQL and Databricks/Genie governed query runners."""

    def query(self, sql: str, params: Sequence[Any] = ()) -> QueryResult:
        """Execute a read-only SQL query and return a structured QueryResult."""
        ...

    def list_tables(self) -> tuple[str, ...]:
        """Return sorted names of all tables and views exposed by the runner."""
        ...

