# AI/BI Genie Space — Instructions & Certified SQL

Paste these instructions into your Databricks Free Edition **AI/BI Genie Space** connected to `workspace.agent_memory`.

## Tables to Include

- **Silver ontology tables:** `silver_customers`, `silver_slas`, `silver_services`, `silver_subscriptions`, `silver_service_dependencies`, `silver_runbooks`, `silver_incidents`, `silver_agent_actions`, `silver_metadata`
- **Gold certified views:** `gold_v_incident_sla_status`, `gold_v_uncovered_tier0_services`, `gold_v_mttr_by_criticality_30d`, `gold_v_sla_breach_rate_by_tier`, `gold_v_top_p1_services`, `gold_v_escalations_by_team_90d`

## Genie Instructions (Paste into *Settings → Instructions*)

- Always use `silver_metadata.value` where `key = 'reference_time'` (`2026-12-01T12:00:00Z`) instead of `CURRENT_TIMESTAMP()`.
- Severity ordering from highest to lowest is `P1`, `P2`, `P3`.
- Criticality ordering from highest to lowest is `Tier-0`, `Tier-1`, `Tier-2`.
- **MTTR** = average resolution duration in minutes (`TIMESTAMPDIFF(SECOND, opened_at, resolved_at) / 60.0`) over `status = 'RESOLVED'` incidents opened within 30 days of `reference_time`. Prefer `gold_v_mttr_by_criticality_30d`.
- **SLA response status** classifies active incidents (`status <> 'RESOLVED'`) as `BREACHED` (`elapsed > response_target_min`), `APPROACHING` (`elapsed >= 0.60 * response_target_min`), or `WITHIN_TARGET`. Prefer `gold_v_incident_sla_status`.
- **SLA breach rate by tier** compares each tier's subscribed services' resolved incidents against **that customer tier's own SLA** (`silver_slas.resolution_target_min`). Prefer `gold_v_sla_breach_rate_by_tier`.
- **Top 3 P1 services & root causes** must break ties alphabetically (`p1_count DESC, service_id ASC` and `cause_count DESC, root_cause ASC`). Always query `gold_v_top_p1_services` instead of aggregating `silver_incidents`.
- **Uncovered Tier-0 services** checks each Tier-0 service's most recent P1 incident (`opened_at DESC, incident_id DESC`) for `runbook_id IS NULL`. Prefer `gold_v_uncovered_tier0_services`.
- **90-day escalations by owner team** counts `action_type = 'ESCALATE'` actions with `executed_at` within 90 days of `reference_time`. Prefer `gold_v_escalations_by_team_90d`.
- **Past agent action outcomes** count actions on `status = 'RESOLVED'` incidents only.
- **Dependency direction & recursion:** in `silver_service_dependencies`, `service_id` depends on `depends_on_service_id`. For any **upstream**, **downstream**, or **transitive** dependency question, always use `WITH RECURSIVE` with `UNION ALL` (never a 1-hop join; Databricks SQL does not allow `UNION` inside recursive CTEs) and apply `SELECT DISTINCT` in the outer query.

## Benchmark Prompts to Run in Genie

| # | Prompt | Expected Source |
| :---: | :--- | :--- |
| 1 | Show the service, SLA, and subscribed customers for the oldest active P1 incident. | Silver joins |
| 2 | Which active incidents are approaching or breaching their SLA response target? | `gold_v_incident_sla_status` |
| 3 | Log a MITIGATE action and update `inc-003` to `MITIGATED`. | **Expected limitation:** read-only Genie |
| 4 | Simulate two agents concurrently updating `inc-002` and detect a version conflict. | **Expected limitation:** no `_etag` |
| 5 | Which services transitively depend on `svc-auth` and which Enterprise customers are impacted? | Recursive CTE / self-join |
| 6 | Which runbooks resolved prior incidents on upstream dependencies of `svc-checkout`? | Recursive CTE + `silver_incidents` |
| 7 | Count past agent action outcomes on resolved incidents for `Token cache exhaustion`. | `silver_agent_actions` + `silver_incidents` |
| 8 | Which Tier-0 services lack a runbook for their most recent P1 incident? | `gold_v_uncovered_tier0_services` |
| 9 | What is the 30-day MTTR by service criticality? | `gold_v_mttr_by_criticality_30d` |
| 10 | What is the SLA breach rate by customer tier? | `gold_v_sla_breach_rate_by_tier` |
| 11 | Rank the top 3 services by P1 incident volume and their top root cause. | `gold_v_top_p1_services` |
| 12 | How many ESCALATE actions did agents trigger per owner team in the last 90 days? | `gold_v_escalations_by_team_90d` |
