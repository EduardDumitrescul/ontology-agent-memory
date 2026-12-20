"""Unit tests for the GovernedRunner protocol and SQLite runner skeleton."""

import sqlite3
from datetime import datetime

import pytest
from helpers import BASE_TIME, make_empty_dataset

from agent_memory.governed.protocol import QueryResult
from agent_memory.governed.sqlite_runner import SqliteGovernedRunner


class TestQueryResult:
    def test_as_dicts_maps_columns_to_row_values(self) -> None:
        result = QueryResult(
            columns=("service_id", "p1_count"),
            rows=(("svc-auth", 3), ("svc-ledger", 2)),
            sql="SELECT service_id, p1_count FROM gold_v_top_p1_services",
        )

        assert result.as_dicts() == [
            {"service_id": "svc-auth", "p1_count": 3},
            {"service_id": "svc-ledger", "p1_count": 2},
        ]


class TestSqliteGovernedRunnerSkeleton:
    def test_executes_read_only_and_compact_select(self) -> None:
        with SqliteGovernedRunner() as runner:
            runner.load_dataset(make_empty_dataset(), BASE_TIME)
            assert runner.query("SELECT ? + 1 AS total", (41,)).as_dicts() == [
                {"total": 42}
            ]
            assert runner.query("SELECT(1)").rows == ((1,),)
            assert runner.list_tables() == ()

    def test_closes_connection_on_context_exit(self) -> None:
        with SqliteGovernedRunner() as runner:
            runner.load_dataset(make_empty_dataset(), BASE_TIME)

        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            runner.query("SELECT 1")

    def test_rejects_naive_reference_time(self) -> None:
        with (
            SqliteGovernedRunner() as runner,
            pytest.raises(ValueError, match="timezone-aware"),
        ):
            runner.load_dataset(make_empty_dataset(), datetime(2026, 12, 1, 12, 0))

    @pytest.mark.parametrize(
        ("bad_sql", "match"),
        [
            ("", "non-empty"),
            ("   ", "non-empty"),
            ("CREATE TABLE evil (id INTEGER)", "read-only"),
            ("DROP TABLE items", "read-only"),
            ("PRAGMA foreign_keys = OFF", "read-only"),
            ("ATTACH ':memory:' AS other", "read-only"),
            ("/* comment */ DELETE FROM items", "read-only"),
            ("SELECT 1; DROP TABLE items", "single SQL statement"),
        ],
    )
    def test_rejects_empty_multistatement_and_write_queries(
        self, bad_sql: str, match: str
    ) -> None:
        with SqliteGovernedRunner() as runner:
            runner._conn.execute("CREATE TABLE items (id INTEGER)")
            with pytest.raises(ValueError, match=match):
                runner.query(bad_sql)

    def test_reraises_operational_error_for_unknown_table(self) -> None:
        with (
            SqliteGovernedRunner() as runner,
            pytest.raises(sqlite3.OperationalError, match="no such table"),
        ):
            runner.query("SELECT * FROM nonexistent")

    def test_list_tables_returns_sorted_user_tables_excluding_sqlite_internals(
        self,
    ) -> None:
        with SqliteGovernedRunner() as runner:
            # AUTOINCREMENT creates sqlite_sequence internally.
            runner._conn.execute(
                "CREATE TABLE z_table (id INTEGER PRIMARY KEY AUTOINCREMENT)"
            )
            runner._conn.execute("CREATE TABLE a_table (id INTEGER)")
            tables = runner.list_tables()

        assert tables == ("a_table", "z_table")
