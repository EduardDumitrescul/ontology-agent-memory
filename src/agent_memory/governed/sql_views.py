"""Certified Gold-layer SQL views for the local SQLite Governed Memory engine."""

from __future__ import annotations

from agent_memory.data.ground_truth import APPROACHING_SLA_RATIO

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
)
