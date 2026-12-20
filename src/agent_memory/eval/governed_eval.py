"""12-scenario benchmark evaluator for any GovernedRunner implementation."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from agent_memory.data.ground_truth import BenchmarkGroundTruth, GroundTruthConfig
from agent_memory.data.models import CustomerTier
from agent_memory.eval.models import ScenarioEvaluation, ScenarioStatus
from agent_memory.governed.protocol import GovernedRunner


def evaluate_governed(
    runner: GovernedRunner,
    ground_truth: BenchmarkGroundTruth,
    config: GroundTruthConfig,
) -> tuple[ScenarioEvaluation, ...]:
    """Run all 12 benchmark scenarios against a GovernedRunner and score them."""
    return (
        _timed(
            1, "A", "Active P1 context lookup", lambda: _check_s1(runner, ground_truth)
        ),
        _timed(
            2, "A", "SLA response status check", lambda: _check_s2(runner, ground_truth)
        ),
        ScenarioEvaluation(
            3,
            "A",
            "Log action & transition to MITIGATED",
            ScenarioStatus.UNSUPPORTED,
            0.0,
            "Read-only lakehouse; live mutations unsupported",
        ),
        ScenarioEvaluation(
            4,
            "A",
            "Concurrent update conflict (412)",
            ScenarioStatus.UNSUPPORTED,
            0.0,
            "No per-record _etag optimistic concurrency",
        ),
        _timed(
            5,
            "B",
            "Downstream svc-auth & Enterprise impact",
            lambda: _check_s5(runner, ground_truth, config),
        ),
        _timed(
            6,
            "B",
            "Upstream resolved runbooks",
            lambda: _check_s6(runner, ground_truth, config),
        ),
        _timed(
            7,
            "B",
            "Action outcomes by failure mode",
            lambda: _check_s7(runner, ground_truth, config),
        ),
        _timed(
            8, "B", "Uncovered Tier-0 services", lambda: _check_s8(runner, ground_truth)
        ),
        _timed(
            9,
            "C",
            "30-day MTTR by criticality",
            lambda: _check_s9(runner, ground_truth),
        ),
        _timed(
            10,
            "C",
            "SLA breach rate by customer tier",
            lambda: _check_s10(runner, ground_truth),
        ),
        _timed(
            11,
            "C",
            "Top 3 P1 services & root causes",
            lambda: _check_s11(runner, ground_truth),
        ),
        _timed(
            12,
            "C",
            "90-day escalations by owner team",
            lambda: _check_s12(runner, ground_truth),
        ),
    )


def _timed(
    scenario_id: int,
    category: str,
    title: str,
    check: Callable[[], bool],
) -> ScenarioEvaluation:
    start = time.perf_counter()
    passed = check()
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    status = ScenarioStatus.PASS if passed else ScenarioStatus.FAIL
    notes = "Exact match" if passed else "Mismatch vs ground truth"
    return ScenarioEvaluation(scenario_id, category, title, status, elapsed_ms, notes)


def _check_s1(runner: GovernedRunner, gt: BenchmarkGroundTruth) -> bool:
    ctx = gt.active_p1_context
    svc = runner.query(
        "SELECT i.service_id, s.sla_id FROM silver_incidents i "
        "JOIN silver_services s ON s.service_id = i.service_id "
        "WHERE i.incident_id = ?",
        (ctx.incident_id,),
    ).rows
    custs = runner.query(
        "SELECT DISTINCT customer_id FROM silver_subscriptions "
        "WHERE service_id = ? ORDER BY customer_id ASC",
        (ctx.service_id,),
    ).rows
    return (
        svc == ((ctx.service_id, ctx.sla_id),)
        and tuple(r[0] for r in custs) == ctx.impacted_customer_ids
    )


def _rows_as_unique_dict(rows: tuple[tuple[Any, ...], ...]) -> dict[Any, Any] | None:
    """Convert 2-column rows to a dict, returning None if duplicate keys appear."""
    mapping = dict(rows)
    return mapping if len(mapping) == len(rows) else None


def _check_s2(runner: GovernedRunner, gt: BenchmarkGroundTruth) -> bool:
    rows = runner.query(
        "SELECT incident_id, sla_response_state FROM gold_v_incident_sla_status"
    ).rows
    actual = _rows_as_unique_dict(rows)
    return actual == {k: v.value for k, v in gt.sla_response_states.items()}


def _check_s5(
    runner: GovernedRunner, gt: BenchmarkGroundTruth, cfg: GroundTruthConfig
) -> bool:
    """Traverse downstream dependents via recursive UNION CTE (cycle-safe)."""
    downstream = runner.query(
        "WITH RECURSIVE dep(service_id) AS ("
        "  SELECT service_id FROM silver_service_dependencies "
        "  WHERE depends_on_service_id = ? "
        "  UNION "
        "  SELECT d.service_id FROM silver_service_dependencies d "
        "  JOIN dep ON d.depends_on_service_id = dep.service_id"
        ") SELECT service_id FROM dep ORDER BY service_id ASC",
        (cfg.core_service_id,),
    ).rows
    downstream_ids = tuple(r[0] for r in downstream)
    impacted_svcs = (cfg.core_service_id, *downstream_ids)
    placeholders = ", ".join("?" for _ in impacted_svcs)
    customers = runner.query(
        f"SELECT DISTINCT c.customer_id FROM silver_subscriptions sub "
        f"JOIN silver_customers c ON c.customer_id = sub.customer_id "
        f"WHERE c.tier = ? AND sub.service_id IN ({placeholders}) "
        f"ORDER BY c.customer_id ASC",
        (CustomerTier.ENTERPRISE.value, *impacted_svcs),
    ).rows
    return (
        downstream_ids == gt.downstream_service_ids
        and tuple(r[0] for r in customers) == gt.impacted_enterprise_customer_ids
    )


def _check_s6(
    runner: GovernedRunner, gt: BenchmarkGroundTruth, cfg: GroundTruthConfig
) -> bool:
    """Find runbooks from resolved upstream incidents, excluding failing service."""
    rows = runner.query(
        "WITH RECURSIVE up(service_id) AS ("
        "  SELECT depends_on_service_id FROM silver_service_dependencies "
        "  WHERE service_id = ? "
        "  UNION "
        "  SELECT d.depends_on_service_id FROM silver_service_dependencies d "
        "  JOIN up ON d.service_id = up.service_id"
        ") SELECT DISTINCT i.runbook_id FROM silver_incidents i "
        "JOIN up ON up.service_id = i.service_id "
        "WHERE i.status = 'RESOLVED' AND i.runbook_id IS NOT NULL "
        "AND i.service_id != ? ORDER BY i.runbook_id ASC",
        (cfg.failing_service_id, cfg.failing_service_id),
    ).rows
    return tuple(r[0] for r in rows) == gt.upstream_resolved_runbook_ids


def _check_s7(
    runner: GovernedRunner, gt: BenchmarkGroundTruth, cfg: GroundTruthConfig
) -> bool:
    rows = runner.query(
        "SELECT a.outcome, COUNT(*) AS cnt FROM silver_agent_actions a "
        "JOIN silver_incidents i ON i.incident_id = a.incident_id "
        "WHERE i.status = 'RESOLVED' AND i.root_cause = ? "
        "GROUP BY a.outcome ORDER BY cnt DESC, a.outcome ASC",
        (cfg.failure_mode,),
    ).rows
    return rows == tuple(gt.failure_mode_action_outcomes.items())


def _check_s8(runner: GovernedRunner, gt: BenchmarkGroundTruth) -> bool:
    rows = runner.query(
        "SELECT service_id FROM gold_v_uncovered_tier0_services "
        "ORDER BY service_id ASC"
    ).rows
    return tuple(r[0] for r in rows) == gt.uncovered_tier0_service_ids


def _check_s9(runner: GovernedRunner, gt: BenchmarkGroundTruth) -> bool:
    rows = runner.query(
        "SELECT criticality, mttr_min FROM gold_v_mttr_by_criticality_30d"
    ).rows
    actual = _rows_as_unique_dict(rows)
    return actual == {k.value: v for k, v in gt.mttr_by_criticality_30d.items()}


def _check_s10(runner: GovernedRunner, gt: BenchmarkGroundTruth) -> bool:
    rows = runner.query(
        "SELECT tier, breach_rate FROM gold_v_sla_breach_rate_by_tier"
    ).rows
    actual = _rows_as_unique_dict(rows)
    return actual == {k.value: v for k, v in gt.sla_breach_rate_by_tier.items()}


def _check_s11(runner: GovernedRunner, gt: BenchmarkGroundTruth) -> bool:
    rows = runner.query(
        "SELECT service_id, p1_count, top_root_cause FROM gold_v_top_p1_services "
        "ORDER BY p1_count DESC, service_id ASC"
    ).rows
    expected = tuple(
        (s.service_id, s.p1_count, s.top_root_cause) for s in gt.top_p1_services
    )
    return rows == expected


def _check_s12(runner: GovernedRunner, gt: BenchmarkGroundTruth) -> bool:
    rows = runner.query(
        "SELECT owner_team, escalation_count FROM gold_v_escalations_by_team_90d"
    ).rows
    actual = _rows_as_unique_dict(rows)
    return actual == gt.escalations_by_team_90d
