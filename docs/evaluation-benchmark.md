# Evaluation Benchmark

**Author:** dveduard | **Reviewers:** NONE  
**Status:** Approved | **References:** [Architectural Study](./architectural-study.md) · [Ontology Schema](./ontology-schema.md)

---

Shared synthetic dataset, 12 benchmark scenarios, and scoring rubric for comparing Operational (Cosmos DB + MCP) vs. Governed (Databricks + Genie).

## 1. Synthetic Dataset Scope

Both stacks load the identical generated Enterprise IT snapshot:
- ~15 `Customer` records (`Enterprise`, `Business`, `Standard`)
- ~12 `Service` records with a directed dependency graph (`Tier-0`, `Tier-1`, `Tier-2`)
- 3 `SLA` definitions
- ~20 `Runbook` documents
- ~60 `Incident` records (mix of active and resolved)
- ~120 `AgentAction` episodic logs

## 2. Benchmark Scenarios (12 Total)

### Category A — Operational & Live State
1. Retrieve full context (service, SLA, impacted customers) for an active P1 incident.
2. Check whether an active incident is approaching or breaching its SLA response target.
3. Log a new `AgentAction` (`MITIGATE`) and transition an incident from `OPEN` to `MITIGATED`.
4. Detect a concurrent update conflict when two agents mutate the same incident.

### Category B — Multi-Hop Ontology Reasoning
5. Given a failing core service (`svc-auth`), identify all downstream dependent services and impacted Enterprise customers.
6. Find candidate runbooks that resolved prior incidents on upstream dependencies of a failing service.
7. Trace which past `AgentAction` outcomes most frequently succeeded for a specific failure mode.
8. Identify all `Tier-0` services lacking a runbook covering their most recent P1 root cause.

### Category C — Governed Analytical Queries
9. Compute 30-day Mean Time to Resolution (MTTR) grouped by service criticality.
10. Calculate SLA breach rate by customer tier (`Enterprise` vs. `Business` vs. `Standard`).
11. Rank the top 3 services contributing to P1 incident volume and their repeat root causes.
12. Audit how many `ESCALATE` actions were triggered by agents per owner team over the last quarter.

## 3. Scoring Metrics

| Metric | Measurement |
| :--- | :--- |
| **Accuracy & Grounding** | Pass / Partial / Fail against deterministic ground truth |
| **Latency** | End-to-end response time (ms for operational, s for analytical) |
| **Write & Concurrency** | Native / Workaround / Unsupported |
| **Governance & Explainability** | Inspectable SQL, lineage & ACLs vs. tool-level audit logs |
| **Operational Effort** | Setup, schema evolution, and query maintenance friction |
