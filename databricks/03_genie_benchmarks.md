# AI/BI Genie — Benchmark Questions & Reference SQL

Register these 10 read/analytical scenarios under **Genie → Examples / Benchmarks** so you can click **Run benchmark** and automatically score Genie's generated SQL against exact reference queries.

*(Scenarios **3** and **4** are live mutations / `_etag` concurrency checks — they are `UNSUPPORTED` by read-only Genie and should be tested once in chat to document the refusal/limitation.)*

---

### 1. Active P1 Context (Category A)
**Question:** Show the service, SLA, and subscribed customers for the oldest active P1 incident.
**Evaluation criteria:** Identifies the single oldest active (`status <> 'RESOLVED'`) P1 incident, returns its `incident_id`, `service_id`, and `sla_id`, and lists all subscribed `customer_id`s for that service.
```sql
WITH target AS (
  SELECT i.incident_id, i.service_id, s.sla_id
  FROM workspace.agent_memory.silver_incidents i
  JOIN workspace.agent_memory.silver_services s ON s.service_id = i.service_id
  WHERE i.status <> 'RESOLVED' AND i.severity = 'P1'
  ORDER BY i.opened_at ASC, i.incident_id ASC
  LIMIT 1
)
SELECT t.incident_id, t.service_id, t.sla_id, sub.customer_id
FROM target t
LEFT JOIN workspace.agent_memory.silver_subscriptions sub
  ON sub.service_id = t.service_id
ORDER BY sub.customer_id ASC;
```

### 2. SLA Response Status (Category A)
**Question:** Which active incidents are approaching or breaching their SLA response target?
**Evaluation criteria:** Lists active incidents with `sla_response_state` (`BREACHED` / `APPROACHING` / `WITHIN_TARGET`), `elapsed_min`, and `response_target_min` using `gold_v_incident_sla_status`.
```sql
SELECT incident_id, service_id, sla_response_state, elapsed_min, response_target_min
FROM workspace.agent_memory.gold_v_incident_sla_status
ORDER BY incident_id ASC;
```

### 5. Downstream `svc-auth` & Enterprise Impact (Category B)
**Question:** Which services transitively depend on `svc-auth` and which Enterprise customers are impacted?
**Evaluation criteria:** Uses transitive dependency traversal starting from `svc-auth` and returns distinct impacted `Enterprise` customers (`customer_id`, `name`).
```sql
WITH RECURSIVE dep AS (
  SELECT service_id
  FROM workspace.agent_memory.silver_service_dependencies
  WHERE depends_on_service_id = 'svc-auth'
  UNION ALL
  SELECT d.service_id
  FROM workspace.agent_memory.silver_service_dependencies d
  JOIN dep ON d.depends_on_service_id = dep.service_id
)
SELECT DISTINCT c.customer_id, c.name
FROM workspace.agent_memory.silver_subscriptions sub
JOIN workspace.agent_memory.silver_customers c ON c.customer_id = sub.customer_id
WHERE c.tier = 'Enterprise'
  AND sub.service_id IN (SELECT service_id FROM dep UNION SELECT 'svc-auth')
ORDER BY c.customer_id ASC;
```

### 6. Upstream Resolved Runbooks (Category B)
**Question:** Which runbooks resolved prior incidents on upstream dependencies of `svc-checkout`?
**Evaluation criteria:** Traverses upstream dependencies of `svc-checkout` (excluding `svc-checkout` itself) and returns distinct non-null `runbook_id`s from resolved incidents.
```sql
WITH RECURSIVE up AS (
  SELECT depends_on_service_id AS service_id
  FROM workspace.agent_memory.silver_service_dependencies
  WHERE service_id = 'svc-checkout'
  UNION ALL
  SELECT d.depends_on_service_id
  FROM workspace.agent_memory.silver_service_dependencies d
  JOIN up ON d.service_id = up.service_id
)
SELECT DISTINCT i.runbook_id
FROM workspace.agent_memory.silver_incidents i
JOIN up ON up.service_id = i.service_id
WHERE i.status = 'RESOLVED'
  AND i.runbook_id IS NOT NULL
  AND i.service_id <> 'svc-checkout'
ORDER BY i.runbook_id ASC;
```

### 7. Action Outcomes by Failure Mode (Category B)
**Question:** Count past agent action outcomes on resolved incidents for `Token cache exhaustion`.
**Evaluation criteria:** Counts `silver_agent_actions` grouped by `outcome` for resolved incidents only where `root_cause = 'Token cache exhaustion'`.
```sql
SELECT a.outcome, COUNT(*) AS outcome_count
FROM workspace.agent_memory.silver_agent_actions a
JOIN workspace.agent_memory.silver_incidents i ON i.incident_id = a.incident_id
WHERE i.status = 'RESOLVED'
  AND i.root_cause = 'Token cache exhaustion'
GROUP BY a.outcome
ORDER BY outcome_count DESC, a.outcome ASC;
```

### 8. Uncovered Tier-0 Services (Category B)
**Question:** Which Tier-0 services lack a runbook for their most recent P1 incident?
**Evaluation criteria:** Returns Tier-0 services (`service_id`, `incident_id`, `root_cause`) lacking a runbook on their most recent P1 incident via `gold_v_uncovered_tier0_services`.
```sql
SELECT service_id, incident_id, root_cause
FROM workspace.agent_memory.gold_v_uncovered_tier0_services
ORDER BY service_id ASC;
```

### 9. 30-Day MTTR by Criticality (Category C)
**Question:** What is the 30-day MTTR by service criticality?
**Evaluation criteria:** Returns 30-day MTTR in minutes (`mttr_min`) and `resolved_count` grouped by `criticality` using `reference_time` (via `gold_v_mttr_by_criticality_30d`).
```sql
SELECT criticality, mttr_min, resolved_count
FROM workspace.agent_memory.gold_v_mttr_by_criticality_30d
ORDER BY criticality ASC;
```

### 10. SLA Breach Rate by Customer Tier (Category C)
**Question:** What is the SLA breach rate by customer tier?
**Evaluation criteria:** Returns `breach_rate` and `resolved_count` per customer `tier` evaluated against each tier's own SLA (via `gold_v_sla_breach_rate_by_tier`).
```sql
SELECT tier, breach_rate, resolved_count
FROM workspace.agent_memory.gold_v_sla_breach_rate_by_tier
ORDER BY tier ASC;
```

### 11. Top 3 P1 Services & Root Causes (Category C)
**Question:** Rank the top 3 services by P1 incident volume and their top root cause.
**Evaluation criteria:** Ranks the top 3 services by `p1_count` with their `top_root_cause` (via `gold_v_top_p1_services`).
```sql
SELECT service_id, p1_count, top_root_cause
FROM workspace.agent_memory.gold_v_top_p1_services
ORDER BY p1_count DESC, service_id ASC;
```

### 12. 90-Day Escalations by Owner Team (Category C)
**Question:** How many ESCALATE actions did agents trigger per owner team in the last 90 days?
**Evaluation criteria:** Returns `escalation_count` of `ESCALATE` actions per `owner_team` in the last 90 days relative to `reference_time` (via `gold_v_escalations_by_team_90d`).
```sql
SELECT owner_team, escalation_count
FROM workspace.agent_memory.gold_v_escalations_by_team_90d
ORDER BY owner_team ASC;
```
