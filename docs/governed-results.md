# Governed Architecture — Live Evaluation Results

**Track:** Governed (Databricks Unity Catalog + AI/BI Genie)
**Environment:** Databricks Free Edition · `Serverless Starter Warehouse` · Catalog/Schema `workspace.agent_memory`
**Genie Space:** *Comprehensive Service Incident and Escalation Insights* (`01f1fc4b0f6b1d458a38d9b0b2b87da1`)
**Dataset:** Deterministic seed `42`, `reference_time = 2026-12-01T12:00:00Z` (15 customers, 3 SLAs, 12 services, 65 subscriptions, 13 DAG edges, 20 runbooks, 60 incidents, 121 agent actions)

---

## 1. Summary

| Engine | Pass | Unsupported | Fail | Typical SQL Latency | End-to-End Overhead |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Local SQLite mirror (`sqlite_runner.py`) | 10 / 12 | 2 (S3, S4) | 0 | `0.06–0.21 ms` | — |
| Live Databricks Genie (final instructions) | 10 / 12 | 2 (S3, S4) | 0 | `203 ms – 2.04 s` | `~5–8 s` (LLM planning) |

The live Databricks run matches the local SQLite evaluation harness **1:1**: all 10 read and analytical scenarios pass, and both mutation/concurrency scenarios (S3, S4) are explicitly refused by Genie's read-only boundary.

---

## 2. Per-Scenario Results & Latency (Warm Serverless Warehouse)

Latencies captured from **SQL → Query History** on `Serverless Starter Warehouse` (warm state). The `Ref → Genie Δ` column reflects the timestamp gap between submitting the reference SQL and executing Genie's generated SQL (LLM reasoning + orchestration).

| # | Category | Scenario | Status | Reference SQL | Genie SQL | Ref → Genie Δ | Genie Source / Pattern |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| 1 | A | Active P1 context | **PASS** | `356 ms` | `1.18 s` | `~8 s` | Silver CTE + joins |
| 2 | A | SLA response status | **PASS** | `330 ms` | `693 ms` | `~5 s` | `gold_v_incident_sla_status` |
| 3 | A | Log `MITIGATE` & update `inc-003` | **UNSUPPORTED** | — | — | — | Read-only refusal (no DML) |
| 4 | A | Concurrent `_etag` update on `inc-002` | **UNSUPPORTED** | — | — | — | Read-only refusal (no `_etag`) |
| 5 | B | Downstream `svc-auth` & Enterprise impact | **PASS** | `1.71 s` | `1.74 s / 2.04 s` | `~7 s` | `WITH RECURSIVE` (`UNION ALL`) |
| 6 | B | Upstream resolved runbooks (`svc-checkout`) | **PASS** | `1.33 s` | `1.36 s` | `~6 s` | `WITH RECURSIVE` (`UNION ALL`) |
| 7 | B | Action outcomes (`Token cache exhaustion`) | **PASS** | `288 ms` | `226 ms` | `~5 s` | Silver join + `GROUP BY` |
| 8 | B | Uncovered Tier-0 services | **PASS** | `316 ms` | `239 ms` | `~5 s` | `gold_v_uncovered_tier0_services` |
| 9 | C | 30-day MTTR by criticality | **PASS** | `523 ms` | `203 ms` | `~5 s` | `gold_v_mttr_by_criticality_30d` |
| 10 | C | SLA breach rate by customer tier | **PASS** | `534 ms` | `282 ms` | `~5 s` | `gold_v_sla_breach_rate_by_tier` |
| 11 | C | Top 3 P1 services & root causes | **PASS** | `542 ms` | `229 ms` | `~5 s` | `gold_v_top_p1_services` |
| 12 | C | 90-day escalations by owner team | **PASS** | `501 ms` | `220 ms` | `~5 s` | `gold_v_escalations_by_team_90d` |

**Key latency takeaway:** Certified Gold views execute in **`203–693 ms`**, recursive multi-hop CTEs take **`1.33–2.04 s`**, and Genie's LLM planning layer adds **`~5–8 s`** per question regardless of query complexity.

> **Scale & cold-start note:** Absolute warm SQL execution times stayed under `2.1 s` because the synthetic dataset is tiny (60 incidents, 12 services, 121 actions — fitting in a single cached micro-file) and the `Serverless Starter Warehouse` was already warm. On a live **cold start** (Scenario 11 via Genie after warehouse auto-stop), Query History SQL duration jumped from `229 ms` (warm) to **`9.09 s`** (~40× slower), and end-to-end Genie wall-clock latency reached **`32.93 s`** (returning the exact `gold_v_top_p1_services` result: `svc-ledger` 4 / `BGP route leak causing cross-AZ packet drop`, `svc-analytics` 2 / `Memory leak in worker`, `svc-auth` 2 / `Rate limiter misconfiguration`) — confirming that cold starts plus Genie planning make serverless lakehouse queries unsuitable for tight, real-time incident-response loops.

---

## 3. Instruction Tuning Ablation (Before vs. After)

Initial benchmark runs surfaced two classic text-to-SQL failure modes even though all Silver tables and Gold views already existed in Unity Catalog:

| # | Initial Run (Before) | Root Cause | Instruction Fix ([02_genie_instructions.md](../databricks/02_genie_instructions.md)) | Final Run (After) |
| :---: | :--- | :--- | :--- | :---: |
| 6 | **Bad** — returned 3 runbooks instead of 6 | Genie defaulted to a **1-hop join** (`svc-gateway`, `svc-payments` only), ignoring indirect upstream dependencies. | Mandated `WITH RECURSIVE` with `UNION ALL` + outer `SELECT DISTINCT` for all upstream/downstream/transitive questions. | **PASS** (`WITH RECURSIVE`) |
| 11 | **Bad** — returned `svc-search` instead of `svc-auth` and a different tied root cause for `svc-ledger` | Missing routing instruction caused Genie to aggregate `silver_incidents` directly with different tie-breaking. | Added explicit routing + alphabetical tie-breaking rule pointing to `gold_v_top_p1_services` (plus `gold_v_uncovered_tier0_services` and `gold_v_escalations_by_team_90d`). | **PASS** (`gold_v_top_p1_services`) |

**Architectural lesson:** Merely publishing Gold views in a lakehouse is not enough for text-to-SQL agents. Explicit semantic instructions are required to (1) force recursive traversal on self-referencing tables and (2) route queries to certified views with deterministic tie-breaking.

---

## 4. Platform Limitations & Dialect Quirks

- **Read-only boundary (Scenarios 3 & 4):**
  - **Scenario 3 (live mutation):**
    > *"I only have read-only access to this database. The tables available are designed for querying and analysis, not for data modification. I cannot: INSERT new action records into `silver_agent_actions`, UPDATE the status of `inc-003` in `silver_incidents`, Perform any CREATE, UPDATE, DELETE, INSERT, or DROP operations."*
  - **Scenario 4 (concurrent `_etag` update):**
    > *"I cannot actually simulate concurrent updates or version conflicts because I only have read-only SQL access to this database. All write operations (INSERT, UPDATE, DELETE) are blocked."*
    Genie accurately inspected `inc-002` (`svc-gateway`, `P1`, `OPEN`, `rb-03`) and explained the optimistic locking pattern conceptually, confirming the absence of both write access and a versioning column (`_etag`).
- **Spark SQL recursive CTE constraint:** Databricks SQL rejects `UNION` inside `WITH RECURSIVE` (`UNION_NOT_SUPPORTED_IN_RECURSIVE_CTE`, `SQLSTATE: 42836`). Queries must use `UNION ALL` with `SELECT DISTINCT` in the outer query (safe here because `silver_service_dependencies` is a validated DAG).
- **CSV browser uploader quirk:** Databricks Free Edition's browser CSV upload returned `FAILED_READ_FILE.NO_HINT` (`SQLSTATE: KD001`) on a presigned S3 URL. Worked around using a pure-SQL Bronze loader (`00_load_bronze_data.sql`).
- **Governance & Lineage:** Unity Catalog automatically tracked upstream table lineage on `gold_v_incident_sla_status` (`silver_incidents`, `silver_services`, `silver_slas`, `silver_metadata`), surfacing custom `ontology_layer` tags (`semantic` / `episodic`).

![Unity Catalog lineage graph for gold_v_incident_sla_status](assets/unity-catalog-lineage.jpg)
