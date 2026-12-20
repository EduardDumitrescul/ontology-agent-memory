-- Databricks Free Edition — Governed Ontology Setup (Unity Catalog + Medallion)
-- Prerequisite: Upload the 8 CSVs from data/generated/csv/ into bronze_* tables
-- inside the `workspace.agent_memory` schema (via UI: Catalog -> Create Table).

CREATE SCHEMA IF NOT EXISTS workspace.agent_memory
COMMENT 'Governed Enterprise IT / Support Ops ontology for agent memory evaluation.';

USE CATALOG workspace;
USE SCHEMA agent_memory;

-- ---------------------------------------------------------------------------
-- 1. Silver Layer — Typed, deduplicated Delta ontology tables
-- ---------------------------------------------------------------------------

CREATE OR REPLACE TABLE silver_metadata (
  key   STRING,
  value TIMESTAMP
) USING DELTA
COMMENT 'Benchmark execution metadata (fixed reference_time for reproducibility).';

INSERT OVERWRITE silver_metadata VALUES
  ('reference_time', TIMESTAMP '2026-12-01T12:00:00Z');

CREATE OR REPLACE TABLE silver_slas USING DELTA
COMMENT 'Contractual response and resolution targets by customer tier (Semantic layer).'
AS
SELECT DISTINCT
  sla_id,
  tier,
  CAST(response_target_min AS INT)   AS response_target_min,
  CAST(resolution_target_min AS INT) AS resolution_target_min,
  escalation_channel
FROM bronze_slas;

CREATE OR REPLACE TABLE silver_customers USING DELTA
COMMENT 'Subscribed enterprise, business, and standard customers (Semantic layer).'
AS
SELECT DISTINCT customer_id, name, tier, region
FROM bronze_customers;

CREATE OR REPLACE TABLE silver_services USING DELTA
COMMENT 'Managed IT services, criticality tiers, and owner teams (Semantic layer).'
AS
SELECT DISTINCT service_id, name, criticality, owner_team, sla_id
FROM bronze_services;

CREATE OR REPLACE TABLE silver_subscriptions USING DELTA
COMMENT 'Many-to-many join linking customers to subscribed services (Semantic layer).'
AS
SELECT DISTINCT customer_id, service_id
FROM bronze_subscriptions;

CREATE OR REPLACE TABLE silver_service_dependencies USING DELTA
COMMENT 'Directed acyclic dependency graph: service_id depends on depends_on_service_id.'
AS
SELECT DISTINCT service_id, depends_on_service_id
FROM bronze_service_dependencies;

CREATE OR REPLACE TABLE silver_runbooks USING DELTA
COMMENT 'Verified troubleshooting and mitigation playbooks (Procedural memory).'
AS
SELECT DISTINCT runbook_id, service_id, title, symptoms, steps_markdown, version
FROM bronze_runbooks;

CREATE OR REPLACE TABLE silver_incidents USING DELTA
COMMENT 'Active and historical support incidents with root causes (Episodic memory).'
AS
SELECT DISTINCT
  incident_id,
  service_id,
  severity,
  status,
  CAST(opened_at AS TIMESTAMP)   AS opened_at,
  CAST(NULLIF(resolved_at, '') AS TIMESTAMP) AS resolved_at,
  root_cause,
  NULLIF(runbook_id, '')         AS runbook_id
FROM bronze_incidents;

CREATE OR REPLACE TABLE silver_agent_actions USING DELTA
COMMENT 'Immutable episodic log of actions executed by support agents (Episodic memory).'
AS
SELECT DISTINCT
  action_id,
  incident_id,
  agent_id,
  action_type,
  summary,
  outcome,
  CAST(executed_at AS TIMESTAMP) AS executed_at
FROM bronze_agent_actions;

-- ---------------------------------------------------------------------------
-- 2. Unity Catalog Governance — Semantic Tags & Access Control Examples
-- ---------------------------------------------------------------------------

ALTER TABLE silver_customers            SET TAGS ('ontology_layer' = 'semantic', 'pii' = 'true');
ALTER TABLE silver_slas                 SET TAGS ('ontology_layer' = 'semantic');
ALTER TABLE silver_services             SET TAGS ('ontology_layer' = 'semantic');
ALTER TABLE silver_subscriptions        SET TAGS ('ontology_layer' = 'semantic');
ALTER TABLE silver_service_dependencies SET TAGS ('ontology_layer' = 'semantic');
ALTER TABLE silver_runbooks             SET TAGS ('ontology_layer' = 'procedural');
ALTER TABLE silver_incidents            SET TAGS ('ontology_layer' = 'episodic');
ALTER TABLE silver_agent_actions        SET TAGS ('ontology_layer' = 'episodic');

COMMENT ON COLUMN silver_customers.name   IS 'Customer organization name (PII-tagged).';
COMMENT ON COLUMN silver_customers.region IS 'Primary cloud region (PII-tagged).';
COMMENT ON COLUMN silver_incidents.runbook_id IS 'Null when no runbook covered the root cause.';

-- Example RBAC / Column-Masking ACL (adjust principals for multi-user workspaces):
-- GRANT USE SCHEMA, SELECT ON SCHEMA workspace.agent_memory TO `sre_analysts`;
-- CREATE OR REPLACE FUNCTION workspace.agent_memory.mask_customer_name(val STRING)
--   RETURN IF(IS_ACCOUNT_GROUP_MEMBER('sre_admins'), val, '***REDACTED***');
-- ALTER TABLE silver_customers ALTER COLUMN name SET MASK workspace.agent_memory.mask_customer_name;

-- ---------------------------------------------------------------------------
-- 3. Gold Layer — 6 Certified Analytical Views (matches ground_truth.py 1:1)
-- ---------------------------------------------------------------------------

CREATE OR REPLACE VIEW gold_v_incident_sla_status
COMMENT 'Active incidents classified as WITHIN_TARGET, APPROACHING (>=60%), or BREACHED.'
AS
SELECT
  i.incident_id,
  i.service_id,
  i.severity,
  i.status,
  s.sla_id,
  sl.response_target_min,
  ROUND(TIMESTAMPDIFF(SECOND, i.opened_at, m.value) / 60.0, 2) AS elapsed_min,
  CASE
    WHEN TIMESTAMPDIFF(SECOND, i.opened_at, m.value) / 60.0 > sl.response_target_min
      THEN 'BREACHED'
    WHEN TIMESTAMPDIFF(SECOND, i.opened_at, m.value) / 60.0 >= sl.response_target_min * 0.60
      THEN 'APPROACHING'
    ELSE 'WITHIN_TARGET'
  END AS sla_response_state
FROM silver_incidents i
JOIN silver_services s   ON s.service_id = i.service_id
JOIN silver_slas sl      ON sl.sla_id = s.sla_id
JOIN silver_metadata m   ON m.key = 'reference_time'
WHERE i.status <> 'RESOLVED';

CREATE OR REPLACE VIEW gold_v_uncovered_tier0_services
COMMENT 'Tier-0 services whose most recent P1 incident has no linked runbook (Scenario 8).'
AS
WITH ranked_p1 AS (
  SELECT
    i.service_id,
    i.incident_id,
    i.root_cause,
    i.runbook_id,
    ROW_NUMBER() OVER (
      PARTITION BY i.service_id
      ORDER BY i.opened_at DESC, i.incident_id DESC
    ) AS rn
  FROM silver_incidents i
  JOIN silver_services s ON s.service_id = i.service_id
  WHERE s.criticality = 'Tier-0' AND i.severity = 'P1'
)
SELECT service_id, incident_id, root_cause
FROM ranked_p1
WHERE rn = 1 AND runbook_id IS NULL;

CREATE OR REPLACE VIEW gold_v_mttr_by_criticality_30d
COMMENT 'Mean Time to Resolution (minutes) over the last 30 days by criticality (Scenario 9).'
AS
SELECT
  s.criticality,
  ROUND(AVG(TIMESTAMPDIFF(SECOND, i.opened_at, i.resolved_at) / 60.0), 2) AS mttr_min,
  COUNT(*) AS resolved_count
FROM silver_incidents i
JOIN silver_services s ON s.service_id = i.service_id
JOIN silver_metadata m ON m.key = 'reference_time'
WHERE i.status = 'RESOLVED'
  AND i.resolved_at IS NOT NULL
  AND i.opened_at >= m.value - INTERVAL 30 DAYS
GROUP BY s.criticality;

CREATE OR REPLACE VIEW gold_v_sla_breach_rate_by_tier
COMMENT 'Resolution SLA breach rate per customer tier against each tier SLA (Scenario 10).'
AS
WITH tier_services AS (
  SELECT DISTINCT c.tier, sub.service_id
  FROM silver_subscriptions sub
  JOIN silver_customers c ON c.customer_id = sub.customer_id
),
tier_incidents AS (
  SELECT
    ts.tier,
    TIMESTAMPDIFF(SECOND, i.opened_at, i.resolved_at) / 60.0 AS duration_min,
    sl.resolution_target_min
  FROM tier_services ts
  JOIN silver_incidents i ON i.service_id = ts.service_id
  JOIN silver_slas sl     ON sl.tier = ts.tier
  WHERE i.status = 'RESOLVED' AND i.resolved_at IS NOT NULL
)
SELECT
  tier,
  ROUND(
    SUM(CASE WHEN duration_min > resolution_target_min THEN 1 ELSE 0 END)
    / CAST(COUNT(*) AS DOUBLE),
    4
  ) AS breach_rate,
  COUNT(*) AS resolved_count
FROM tier_incidents
GROUP BY tier;

CREATE OR REPLACE VIEW gold_v_top_p1_services
COMMENT 'Top 3 services by P1 incident volume and their most frequent root cause (Scenario 11).'
AS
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
LIMIT 3;

CREATE OR REPLACE VIEW gold_v_escalations_by_team_90d
COMMENT 'Agent ESCALATE action count per owning team over the last 90 days (Scenario 12).'
AS
SELECT
  s.owner_team,
  COUNT(*) AS escalation_count
FROM silver_agent_actions a
JOIN silver_incidents i ON i.incident_id = a.incident_id
JOIN silver_services s  ON s.service_id = i.service_id
JOIN silver_metadata m  ON m.key = 'reference_time'
WHERE a.action_type = 'ESCALATE'
  AND a.executed_at >= m.value - INTERVAL 90 DAYS
GROUP BY s.owner_team;
