"""Certified Gold-layer SQL views for the local SQLite Governed Memory engine."""

from __future__ import annotations

from agent_memory.data.ground_truth import (
    APPROACHING_SLA_RATIO,
    ESCALATION_WINDOW_DAYS,
    MTTR_WINDOW_DAYS,
    TOP_P1_SERVICE_LIMIT,
)

# SQLite views mirror ground_truth.py 1:1 using julianday() for timezone-safe math.
# Databricks/Spark SQL callers should apply ORDER BY in outer queries.
GOLD_VIEW_DEFINITIONS: tuple[tuple[str, str], ...] = (
    (
        "gold_v_incident_sla_status",
        f"""
        CREATE VIEW gold_v_incident_sla_status AS
        SELECT
            i.incident_id,
            i.service_id,
            i.severity,
            i.status,
            s.sla_id,
            sl.response_target_min,
            ROUND((julianday(m.value) - julianday(i.opened_at)) * 1440.0, 2)
                AS elapsed_min,
            CASE
                WHEN (julianday(m.value) - julianday(i.opened_at)) * 1440.0
                    > sl.response_target_min THEN 'BREACHED'
                WHEN (julianday(m.value) - julianday(i.opened_at)) * 1440.0
                    >= sl.response_target_min * {APPROACHING_SLA_RATIO}
                    THEN 'APPROACHING'
                ELSE 'WITHIN_TARGET'
            END AS sla_response_state
        FROM silver_incidents i
        JOIN silver_services s ON s.service_id = i.service_id
        JOIN silver_slas sl ON sl.sla_id = s.sla_id
        JOIN silver_metadata m ON m.key = 'reference_time'
        WHERE i.status != 'RESOLVED'
        ORDER BY i.incident_id ASC
        """,
    ),
    (
        "gold_v_uncovered_tier0_services",
        """
        CREATE VIEW gold_v_uncovered_tier0_services AS
        WITH ranked_p1 AS (
            SELECT
                i.service_id,
                i.incident_id,
                i.root_cause,
                i.runbook_id,
                ROW_NUMBER() OVER (
                    PARTITION BY i.service_id
                    ORDER BY julianday(i.opened_at) DESC, i.incident_id DESC
                ) AS rn
            FROM silver_incidents i
            JOIN silver_services s ON s.service_id = i.service_id
            WHERE s.criticality = 'Tier-0'
              AND i.severity = 'P1'
        )
        SELECT service_id, incident_id, root_cause
        FROM ranked_p1
        WHERE rn = 1
          AND runbook_id IS NULL
        ORDER BY service_id ASC
        """,
    ),
    (
        "gold_v_mttr_by_criticality_30d",
        f"""
        CREATE VIEW gold_v_mttr_by_criticality_30d AS
        SELECT
            s.criticality,
            ROUND(
                AVG((julianday(i.resolved_at) - julianday(i.opened_at)) * 1440.0),
                2
            ) AS mttr_min,
            COUNT(*) AS resolved_count
        FROM silver_incidents i
        JOIN silver_services s ON s.service_id = i.service_id
        JOIN silver_metadata m ON m.key = 'reference_time'
        WHERE i.status = 'RESOLVED'
          AND i.resolved_at IS NOT NULL
          AND julianday(i.opened_at) >= julianday(m.value) - {MTTR_WINDOW_DAYS}.0
        GROUP BY s.criticality
        ORDER BY s.criticality ASC
        """,
    ),
    (
        "gold_v_sla_breach_rate_by_tier",
        """
        CREATE VIEW gold_v_sla_breach_rate_by_tier AS
        WITH tier_services AS (
            SELECT DISTINCT c.tier, sub.service_id
            FROM silver_subscriptions sub
            JOIN silver_customers c ON c.customer_id = sub.customer_id
        ),
        tier_incidents AS (
            SELECT
                ts.tier,
                (julianday(i.resolved_at) - julianday(i.opened_at)) * 1440.0
                    AS duration_min,
                sl.resolution_target_min
            FROM tier_services ts
            JOIN silver_incidents i ON i.service_id = ts.service_id
            JOIN silver_slas sl ON sl.tier = ts.tier
            WHERE i.status = 'RESOLVED'
              AND i.resolved_at IS NOT NULL
        )
        SELECT
            tier,
            ROUND(
                CAST(
                    SUM(
                        CASE WHEN duration_min > resolution_target_min THEN 1 ELSE 0 END
                    )
                    AS REAL
                ) / COUNT(*),
                4
            ) AS breach_rate,
            COUNT(*) AS resolved_count
        FROM tier_incidents
        GROUP BY tier
        ORDER BY tier ASC
        """,
    ),
    (
        "gold_v_top_p1_services",
        f"""
        CREATE VIEW gold_v_top_p1_services AS
        WITH cause_counts AS (
            SELECT service_id, root_cause, COUNT(*) AS cause_count
            FROM silver_incidents
            WHERE severity = 'P1'
            GROUP BY service_id, root_cause
        ),
        top_causes AS (
            SELECT
                service_id,
                root_cause AS top_root_cause,
                ROW_NUMBER() OVER (
                    PARTITION BY service_id
                    ORDER BY cause_count DESC, root_cause ASC
                ) AS rn
            FROM cause_counts
        ),
        service_totals AS (
            SELECT service_id, COUNT(*) AS p1_count
            FROM silver_incidents
            WHERE severity = 'P1'
            GROUP BY service_id
        )
        SELECT st.service_id, st.p1_count, tc.top_root_cause
        FROM service_totals st
        JOIN top_causes tc ON tc.service_id = st.service_id AND tc.rn = 1
        ORDER BY st.p1_count DESC, st.service_id ASC
        LIMIT {TOP_P1_SERVICE_LIMIT}
        """,
    ),
    (
        "gold_v_escalations_by_team_90d",
        f"""
        CREATE VIEW gold_v_escalations_by_team_90d AS
        SELECT
            s.owner_team,
            COUNT(*) AS escalation_count
        FROM silver_agent_actions a
        JOIN silver_incidents i ON i.incident_id = a.incident_id
        JOIN silver_services s ON s.service_id = i.service_id
        JOIN silver_metadata m ON m.key = 'reference_time'
        WHERE a.action_type = 'ESCALATE'
          AND julianday(a.executed_at)
              >= julianday(m.value) - {ESCALATION_WINDOW_DAYS}.0
        GROUP BY s.owner_team
        ORDER BY s.owner_team ASC
        """,
    ),
)
