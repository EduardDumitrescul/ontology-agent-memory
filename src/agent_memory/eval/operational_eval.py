"""12-scenario benchmark evaluator for any `OntologyStore` operational backend."""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Callable

from agent_memory.data.ground_truth import BenchmarkGroundTruth, GroundTruthConfig
from agent_memory.data.models import (
    ActionType,
    CustomerTier,
    Incident,
    IncidentSeverity,
    IncidentStatus,
    ServiceCriticality,
)
from agent_memory.eval.models import ScenarioEvaluation, ScenarioStatus
from agent_memory.operational.mcp import OntologyMcpTools
from agent_memory.operational.store import OntologyStore

# OntologyStore.traverse_dependencies requires a positive depth; a high ceiling
# matches ground_truth.py's unbounded BFS without extra store round-trips.
_FULL_GRAPH_DEPTH = 1_000
_MITIGATE_ACTION_SUMMARY = "Applied operational runbook mitigation"
_MITIGATE_ACTION_OUTCOME = "SUCCESS"


def evaluate_operational(
    store: OntologyStore,
    ground_truth: BenchmarkGroundTruth,
    config: GroundTruthConfig,
) -> tuple[ScenarioEvaluation, ...]:
    """Run all 12 benchmark scenarios against an `OntologyStore` and score them.

    Category A (S1-S4) and graph traversal scenarios (S5-S6) execute through
    `OntologyMcpTools`; global multi-entity scans (S7-S8) use cross-partition
    store queries; governed BI analytics (S9-S12) are marked `UNSUPPORTED`.
    Note: S3 and S4 perform live operational mutations on `store`.
    """
    tools = OntologyMcpTools(store)
    return (
        _timed(
            1,
            "A",
            "Active P1 context lookup",
            lambda: _check_s1(tools, ground_truth, config),
        ),
        _timed(
            2,
            "A",
            "SLA response status check",
            lambda: _check_s2(tools, ground_truth, config),
        ),
        _timed(
            3,
            "A",
            "Log action & transition to MITIGATED",
            lambda: _check_s3(tools, ground_truth, config),
        ),
        _timed(
            4,
            "A",
            "Concurrent update conflict (412)",
            lambda: _check_s4(tools, ground_truth, config),
        ),
        _timed(
            5,
            "B",
            "Downstream svc-auth & Enterprise impact",
            lambda: _check_s5(tools, ground_truth, config),
        ),
        _timed(
            6,
            "B",
            "Upstream resolved runbooks",
            lambda: _check_s6(tools, ground_truth, config),
        ),
        _timed(
            7,
            "B",
            "Action outcomes by failure mode",
            lambda: _check_s7(store, ground_truth, config),
        ),
        _timed(
            8,
            "B",
            "Uncovered Tier-0 services",
            lambda: _check_s8(store, ground_truth),
        ),
        ScenarioEvaluation(
            9,
            "C",
            "30-day MTTR by criticality",
            ScenarioStatus.UNSUPPORTED,
            0.0,
            "Operational OLTP store; no certified SQL analytical views",
        ),
        ScenarioEvaluation(
            10,
            "C",
            "SLA breach rate by customer tier",
            ScenarioStatus.UNSUPPORTED,
            0.0,
            "Operational OLTP store; no cross-entity tier SLA analytical views",
        ),
        ScenarioEvaluation(
            11,
            "C",
            "Top 3 P1 services & root causes",
            ScenarioStatus.UNSUPPORTED,
            0.0,
            "Operational OLTP store; no governed BI ranking or certified SQL",
        ),
        ScenarioEvaluation(
            12,
            "C",
            "90-day escalations by owner team",
            ScenarioStatus.UNSUPPORTED,
            0.0,
            "Operational OLTP store; no columnar analytical scans or lineage",
        ),
    )


def _timed(
    scenario_id: int,
    category: str,
    title: str,
    check: Callable[[], tuple[bool, str]],
) -> ScenarioEvaluation:
    start = time.perf_counter()
    passed, detail = check()
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    status = ScenarioStatus.PASS if passed else ScenarioStatus.FAIL
    notes = detail if passed else f"Mismatch vs ground truth ({detail})"
    return ScenarioEvaluation(scenario_id, category, title, status, elapsed_ms, notes)


def _check_s1(
    tools: OntologyMcpTools, gt: BenchmarkGroundTruth, cfg: GroundTruthConfig
) -> tuple[bool, str]:
    ctx = gt.active_p1_context
    res = tools.get_incident_context(
        ctx.incident_id, as_of=cfg.reference_time.isoformat()
    )
    if res["status"] != "ok":
        return False, f"MCP error: {res.get('error', 'unknown')}"
    ru = float(res["metrics"]["ru_charge"])
    cross_part = bool(res["metrics"]["cross_partition"])
    matched = (
        res["incident"]["incident_id"] == ctx.incident_id
        and res["service"]["service_id"] == ctx.service_id
        and res["sla"]["sla_id"] == ctx.sla_id
        and tuple(c["customer_id"] for c in res["impacted_customers"])
        == ctx.impacted_customer_ids
        and not cross_part
    )
    if matched:
        return True, f"Single-partition MCP read ({ru:.1f} RU)"
    return False, f"MCP read, cross_partition={cross_part} ({ru:.1f} RU)"


def _check_s2(
    tools: OntologyMcpTools, gt: BenchmarkGroundTruth, cfg: GroundTruthConfig
) -> tuple[bool, str]:
    listing = tools.list_active_incidents()
    if listing["status"] != "ok":
        return False, f"MCP error: {listing.get('error', 'unknown')}"

    total_ru = float(listing["metrics"]["ru_charge"])
    incidents = listing["incidents"]
    states: dict[str, str] = {}
    for inc in incidents:
        ctx = tools.get_incident_context(
            inc["incident_id"], as_of=cfg.reference_time.isoformat()
        )
        if ctx["status"] != "ok":
            return False, f"MCP error: {ctx.get('error', 'unknown')}"
        total_ru += float(ctx["metrics"]["ru_charge"])
        states[inc["incident_id"]] = ctx["sla_response_state"]

    expected = {k: v.value for k, v in gt.sla_response_states.items()}
    matched = len(states) == len(incidents) and states == expected
    return matched, f"MCP active context checks ({total_ru:.1f} RU)"


def _check_s3(
    tools: OntologyMcpTools, gt: BenchmarkGroundTruth, cfg: GroundTruthConfig
) -> tuple[bool, str]:
    inc_id = gt.mitigate_incident_id
    as_of = cfg.reference_time.isoformat()
    before = tools.get_incident_context(inc_id, as_of=as_of)
    if before["status"] != "ok":
        return False, f"MCP error: {before.get('error', 'unknown')}"
    if before["incident"]["status"] != IncidentStatus.OPEN.value:
        return (
            False,
            f"Expected OPEN precondition, found {before['incident']['status']}",
        )

    logged = tools.log_agent_action(
        inc_id,
        ActionType.MITIGATE.value,
        _MITIGATE_ACTION_SUMMARY,
        _MITIGATE_ACTION_OUTCOME,
        executed_at=as_of,
    )
    if logged["status"] != "ok":
        return False, f"Action log error: {logged.get('error', 'unknown')}"

    updated = tools.update_incident_status(
        inc_id, IncidentStatus.MITIGATED.value, before["etag"]
    )
    if updated["status"] != "ok":
        return False, f"Status update error: {updated.get('error', 'unknown')}"

    after = tools.get_incident_context(inc_id, as_of=as_of)
    if after["status"] != "ok":
        return False, f"Verification read error: {after.get('error', 'unknown')}"

    total_ru = sum(
        float(r["metrics"]["ru_charge"]) for r in (before, logged, updated, after)
    )
    action = logged["action"]
    etag_rotated = after["etag"] != before["etag"]
    action_persisted = (
        action in after["recent_actions"]
        and action not in before["recent_actions"]
    )
    matched = (
        after["incident"]["status"] == IncidentStatus.MITIGATED.value
        and after["etag"] == updated["etag"]
        and etag_rotated
        and action_persisted
        and action["action_type"] == ActionType.MITIGATE.value
        and action["outcome"] == _MITIGATE_ACTION_OUTCOME
    )
    if matched:
        return True, f"Native MCP write + _etag rotation ({total_ru:.1f} RU)"
    return (
        False,
        f"status={after['incident']['status']}, etag_rotated={etag_rotated}, "
        f"action_persisted={action_persisted} ({total_ru:.1f} RU)",
    )


def _check_s4(
    tools: OntologyMcpTools, gt: BenchmarkGroundTruth, cfg: GroundTruthConfig
) -> tuple[bool, str]:
    inc_id = gt.concurrency_incident_id
    as_of = cfg.reference_time.isoformat()
    agent_a = tools.get_incident_context(inc_id, as_of=as_of)
    agent_b = tools.get_incident_context(inc_id, as_of=as_of)
    if agent_a["status"] != "ok" or agent_b["status"] != "ok":
        return False, "MCP context read failed"

    current_status = agent_a["incident"]["status"]
    winner_status = (
        IncidentStatus.INVESTIGATING.value
        if current_status != IncidentStatus.INVESTIGATING.value
        else IncidentStatus.MITIGATED.value
    )
    loser_status = (
        IncidentStatus.MITIGATED.value
        if winner_status != IncidentStatus.MITIGATED.value
        else IncidentStatus.OPEN.value
    )

    winner = tools.update_incident_status(inc_id, winner_status, agent_a["etag"])
    if winner["status"] != "ok":
        return False, f"Winner update failed: {winner.get('error', 'unknown')}"

    conflict = tools.update_incident_status(inc_id, loser_status, agent_b["etag"])
    after = tools.get_incident_context(inc_id, as_of=as_of)
    if after["status"] != "ok":
        return False, "Post-conflict verification read failed"

    # Conflict payloads omit `metrics` in OntologyMcpTools, so sum successful calls.
    total_ru = sum(
        float(r["metrics"]["ru_charge"]) for r in (agent_a, agent_b, winner, after)
    )
    matched = (
        agent_a["etag"] == agent_b["etag"]
        and winner["etag"] != agent_a["etag"]
        and conflict["status"] == "conflict"
        and conflict.get("http_status") == gt.expected_conflict_status
        and after["incident"]["status"] == winner_status
        and after["etag"] == winner["etag"]
    )
    if matched:
        return True, f"Native HTTP 412 _etag conflict ({total_ru:.1f} RU)"
    return (
        False,
        f"conflict status={conflict['status']} ({total_ru:.1f} RU)",
    )


def _check_s5(
    tools: OntologyMcpTools, gt: BenchmarkGroundTruth, cfg: GroundTruthConfig
) -> tuple[bool, str]:
    res = tools.traverse_dependencies(
        cfg.core_service_id, depth=_FULL_GRAPH_DEPTH, direction="downstream"
    )
    if res["status"] != "ok":
        return False, f"MCP error: {res.get('error', 'unknown')}"

    ru = float(res["metrics"]["ru_charge"])
    downstream = tuple(res["downstream_service_ids"])
    enterprise = tuple(
        c["customer_id"]
        for c in res["impacted_customers"]
        if c["tier"] == CustomerTier.ENTERPRISE.value
    )
    matched = (
        downstream == gt.downstream_service_ids
        and enterprise == gt.impacted_enterprise_customer_ids
    )
    return matched, f"MCP downstream BFS ({ru:.1f} RU)"


def _check_s6(
    tools: OntologyMcpTools, gt: BenchmarkGroundTruth, cfg: GroundTruthConfig
) -> tuple[bool, str]:
    res = tools.traverse_dependencies(
        cfg.failing_service_id, depth=_FULL_GRAPH_DEPTH, direction="upstream"
    )
    if res["status"] != "ok":
        return False, f"MCP error: {res.get('error', 'unknown')}"

    ru = float(res["metrics"]["ru_charge"])
    runbook_ids = tuple(
        sorted(
            {
                inc["runbook_id"]
                for inc in res["linked_incidents"]
                if inc["status"] == IncidentStatus.RESOLVED.value
                and inc["runbook_id"] is not None
                and inc["service_id"] != cfg.failing_service_id
            }
        )
    )
    return (
        runbook_ids == gt.upstream_resolved_runbook_ids,
        f"MCP upstream BFS ({ru:.1f} RU)",
    )


def _check_s7(
    store: OntologyStore, gt: BenchmarkGroundTruth, cfg: GroundTruthConfig
) -> tuple[bool, str]:
    incidents, inc_metrics = store.query_incidents(
        status=IncidentStatus.RESOLVED, root_cause=cfg.failure_mode
    )
    total_ru = inc_metrics.ru_charge
    counts: Counter[str] = Counter()
    for inc in incidents:
        actions, act_metrics = store.query_agent_actions(
            incident_id=inc.incident_id
        )
        total_ru += act_metrics.ru_charge
        counts.update(act.outcome for act in actions)

    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    matched = ordered == list(gt.failure_mode_action_outcomes.items())
    return matched, f"Cross-partition scan + app aggregation ({total_ru:.1f} RU)"


def _check_s8(
    store: OntologyStore, gt: BenchmarkGroundTruth
) -> tuple[bool, str]:
    services, svc_metrics = store.list_services()
    p1_incidents, inc_metrics = store.query_incidents(severity=IncidentSeverity.P1)
    total_ru = svc_metrics.ru_charge + inc_metrics.ru_charge

    tier0_ids = {
        s.service_id for s in services if s.criticality is ServiceCriticality.TIER_0
    }
    latest_p1: dict[str, Incident] = {}
    for inc in p1_incidents:
        if inc.service_id not in tier0_ids:
            continue
        prev = latest_p1.get(inc.service_id)
        if prev is None or (inc.opened_at, inc.incident_id) > (
            prev.opened_at,
            prev.incident_id,
        ):
            latest_p1[inc.service_id] = inc

    uncovered = tuple(
        sorted(svc_id for svc_id, inc in latest_p1.items() if inc.runbook_id is None)
    )
    return (
        uncovered == gt.uncovered_tier0_service_ids,
        f"Cross-partition scan + app aggregation ({total_ru:.1f} RU)",
    )
