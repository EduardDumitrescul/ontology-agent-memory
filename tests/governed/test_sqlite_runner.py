"""Unit tests for the GovernedRunner protocol and SQLite runner skeleton."""

import sqlite3
from datetime import datetime

import pytest
from helpers import BASE_TIME, make_empty_dataset, make_mini_dataset

from agent_memory.data.generator import DEFAULT_REFERENCE_TIME, generate_dataset
from agent_memory.data.ground_truth import GroundTruthConfig, compute_ground_truth
from agent_memory.data.models import SLA, CustomerTier
from agent_memory.governed.protocol import QueryResult
from agent_memory.governed.sql_views import GOLD_VIEW_DEFINITIONS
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
            assert "bronze_incidents" in runner.list_tables()
            assert "silver_incidents" in runner.list_tables()
            assert "silver_metadata" in runner.list_tables()

    def test_deduplicates_duplicate_records_in_silver(self) -> None:
        base = make_mini_dataset()
        ds = make_mini_dataset(customers=(*base.customers, base.customers[0]))
        with SqliteGovernedRunner() as runner:
            runner.load_dataset(ds, BASE_TIME)
            bronze_cnt = runner.query("SELECT COUNT(*) FROM bronze_customers").rows[0][
                0
            ]
            silver_cnt = runner.query("SELECT COUNT(*) FROM silver_customers").rows[0][
                0
            ]

        assert bronze_cnt == len(base.customers) + 1
        assert silver_cnt == len(base.customers)

    def test_reload_dataset_replaces_previous_state_cleanly(self) -> None:
        with SqliteGovernedRunner() as runner:
            runner.load_dataset(make_mini_dataset(), BASE_TIME)
            runner.load_dataset(make_empty_dataset(), BASE_TIME)
            count = runner.query("SELECT COUNT(*) FROM silver_incidents").rows[0][0]

        assert count == 0

    def test_rejects_duplicate_sla_for_same_tier(self) -> None:
        dup_slas = (
            SLA("sla-ent-1", CustomerTier.ENTERPRISE, 10, 60, "#ent-1"),
            SLA("sla-ent-2", CustomerTier.ENTERPRISE, 15, 90, "#ent-2"),
        )
        with (
            SqliteGovernedRunner() as runner,
            pytest.raises(ValueError, match="Duplicate SLA"),
        ):
            runner.load_dataset(make_mini_dataset(slas=dup_slas), BASE_TIME)

    def test_gold_views_handle_empty_dataset_cleanly(self) -> None:
        with SqliteGovernedRunner() as runner:
            runner.load_dataset(make_empty_dataset(), BASE_TIME)
            for view_name, _ in GOLD_VIEW_DEFINITIONS:
                assert runner.query(f"SELECT * FROM {view_name}").rows == ()

    def test_sla_status_and_uncovered_views_match_ground_truth(self) -> None:
        dataset = generate_dataset()
        gt = compute_ground_truth(
            dataset, GroundTruthConfig(reference_time=DEFAULT_REFERENCE_TIME)
        )
        with SqliteGovernedRunner() as runner:
            runner.load_dataset(dataset, DEFAULT_REFERENCE_TIME)
            sla_rows = runner.query(
                "SELECT incident_id, sla_response_state "
                "FROM gold_v_incident_sla_status"
            ).rows
            uncovered = runner.query(
                "SELECT service_id FROM gold_v_uncovered_tier0_services"
            ).rows

        assert {r[0]: r[1] for r in sla_rows} == {
            k: v.value for k, v in gt.sla_response_states.items()
        }
        assert tuple(r[0] for r in uncovered) == gt.uncovered_tier0_service_ids

    def test_mttr_and_sla_breach_views_match_ground_truth(self) -> None:
        dataset = generate_dataset()
        gt = compute_ground_truth(
            dataset, GroundTruthConfig(reference_time=DEFAULT_REFERENCE_TIME)
        )
        with SqliteGovernedRunner() as runner:
            runner.load_dataset(dataset, DEFAULT_REFERENCE_TIME)
            mttr = runner.query(
                "SELECT criticality, mttr_min FROM gold_v_mttr_by_criticality_30d"
            ).rows
            breaches = runner.query(
                "SELECT tier, breach_rate FROM gold_v_sla_breach_rate_by_tier"
            ).rows

        assert {r[0]: r[1] for r in mttr} == {
            k.value: v for k, v in gt.mttr_by_criticality_30d.items()
        }
        assert {r[0]: r[1] for r in breaches} == {
            k.value: v for k, v in gt.sla_breach_rate_by_tier.items()
        }

    def test_top_p1_and_escalations_views_match_ground_truth(self) -> None:
        dataset = generate_dataset()
        gt = compute_ground_truth(
            dataset, GroundTruthConfig(reference_time=DEFAULT_REFERENCE_TIME)
        )
        with SqliteGovernedRunner() as runner:
            runner.load_dataset(dataset, DEFAULT_REFERENCE_TIME)
            top_rows = runner.query(
                "SELECT service_id, p1_count, top_root_cause "
                "FROM gold_v_top_p1_services"
            ).rows
            escalations = runner.query(
                "SELECT owner_team, escalation_count "
                "FROM gold_v_escalations_by_team_90d"
            ).rows

        assert top_rows == tuple(
            (s.service_id, s.p1_count, s.top_root_cause) for s in gt.top_p1_services
        )
        assert {r[0]: r[1] for r in escalations} == gt.escalations_by_team_90d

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
