# Operational Architecture — Evaluation Results

**Track:** Operational (Azure Cosmos DB NoSQL + FastMCP + Gemini / Ollama Agent)
**Backends Verified:** `LocalCosmosStore` (in-memory `/pk` mirror) · `AzureCosmosStore` (`azure-cosmos` NoSQL adapter, verified **live** against the Docker Azure Cosmos DB Linux Emulator `vnext-EN20261123` and offline against `FakeCosmosContainer`)
**Dataset:** Deterministic seed `42`, `reference_time = 2026-12-01T12:00:00Z` (15 customers, 3 SLAs, 12 services, 65 subscriptions, 13 DAG edges, 20 runbooks, 60 incidents, 121 agent actions)

---

## 1. Summary & Side-by-Side Comparison

| Stack | Cat A (S1–S4) | Cat B (S5–S8) | Cat C (S9–S12) | Total | Typical Store Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Operational** (`LocalCosmosStore` + MCP) | **4 / 4 PASS** | **4 / 4 PASS** | 4 UNSUPPORTED | **8 / 12 PASS** | `0.07–0.80 ms` (in-mem) |
| **Operational** (`AzureCosmosStore` + Docker Emulator, live) | **4 / 4 PASS** | **4 / 4 PASS** | 4 UNSUPPORTED | **8 / 12 PASS** | `36.15–215.27 ms` (`56.31 ms` S1) |
| **Governed** (Databricks + Genie, [governed-results.md](./governed-results.md)) | 2 / 4 PASS *(S3, S4 UNSUP)* | **4 / 4 PASS** | **4 / 4 PASS** | **10 / 12 PASS** | `203 ms – 2.04 s` SQL + `~5–8 s` Genie |
| **Hybrid Pattern** *(projected union; CDC not implemented)* | Projected 4 / 4 | Projected 4 / 4 | Projected 4 / 4 | **Projected 12 / 12** | Hot loop in ms · BI in s |

Both Operational backends (`LocalCosmosStore` and `AzureCosmosStore`) pass the exact same **87-test contract suite** and **12-scenario evaluator** (`evaluate_operational`) 1:1.

---

## 2. Per-Scenario Results (`evaluate_operational`, `seed=42`)

| # | Category | Scenario | Status | Local Latency | Local RU (est.) | Cosmos Emulator Latency (live) | Cosmos Emulator RU (live)* | Access Pattern |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | A | Active P1 context lookup | **PASS** | `0.25 ms` | `5.5 RU` | `56.31 ms` | `5.0 RU` | Single-partition MCP point reads + batched catalog customer lookup (`pk = inc-002`, `svc-gateway`, `catalog`) |
| 2 | A | SLA response status check | **PASS** | `0.69 ms` | `91.0 RU` | `215.27 ms` | `16.0 RU` | Active incident scan + per-incident MCP context checks |
| 3 | A | Log `MITIGATE` & transition `inc-003` | **PASS** | `0.49 ms` | `21.0 RU` | `195.77 ms` | `14.0 RU` | Native MCP write + `_etag` rotation (`OPEN → MITIGATED`) |
| 4 | A | Concurrent `_etag` update (`412`) | **PASS** | `0.39 ms` | `21.5 RU` | `212.25 ms` | `17.0 RU` | Native `If-Match` HTTP `412 Precondition Failed` conflict |
| 5 | B | Downstream `svc-auth` & Enterprise impact | **PASS** | `0.80 ms` | `82.5 RU` | `102.69 ms` | `10.0 RU` | MCP BFS over denormalized `depended_on_by` + batched catalog lookup |
| 6 | B | Upstream resolved runbooks (`svc-checkout`) | **PASS** | `0.59 ms` | `79.5 RU` | `76.54 ms` | `7.0 RU` | MCP BFS over denormalized `depends_on` + incident lookup |
| 7 | B | Action outcomes (`Token cache exhaustion`) | **PASS** | `0.10 ms` | `89.5 RU` | `88.07 ms` | `7.0 RU` | Cross-partition `Incident` scan + per-partition action fetch + Python `Counter` |
| 8 | B | Uncovered Tier-0 services | **PASS** | `0.07 ms` | `91.4 RU` | `36.15 ms` | `2.0 RU` | Cross-partition `Service` + `P1 Incident` scan + app-side ranking |
| 9 | C | 30-day MTTR by criticality | **UNSUPPORTED** | `—` | `—` | `—` | `—` | No certified SQL analytical views or columnar scan engine |
| 10 | C | SLA breach rate by customer tier | **UNSUPPORTED** | `—` | `—` | `—` | `—` | No cross-entity tier SLA joins or governed metric definitions |
| 11 | C | Top 3 P1 services & root causes | **UNSUPPORTED** | `—` | `—` | `—` | `—` | No governed BI ranking or deterministic certified SQL views |
| 12 | C | 90-day escalations by owner team | **UNSUPPORTED** | `—` | `—` | `—` | `—` | No columnar 90-day action scans or Unity Catalog lineage |

*\*Live Emulator RU values reflect the `x-ms-request-charge` headers returned by the Docker Cosmos DB Linux Emulator (`vnext-EN20261123`), which meters a simplified `1.0 RU` per request (effectively counting HTTP round-trips: e.g., S1 = 5 requests, S8 = 2 cross-partition queries). Production Azure Cosmos DB scales RU cost proportionally to document size, index lookups, and fan-out partitions — modeled in the **Local RU (est.)** column.*

---

## 3. Operational Architecture Highlights

- **Single-Container Polymorphic Partitioning (`/pk`):**
  - `pk = incident_id` co-locates `Incident` and its `AgentAction` log → fast single-partition context lookup (`56.31 ms` / `5.0 RU` on the live Docker Emulator; `0.25 ms` / `5.5 RU` local) and single-partition writes with zero cross-partition overhead.
  - `pk = service_id` co-locates denormalized `Service` adjacency lists (`depends_on`, `depended_on_by`, `subscribed_customer_ids`) with embedded `Runbook` documents → single-partition hybrid vector + lexical search.
  - `pk = "catalog"` stores small, cacheable `Customer`, `SLA`, and `Metadata` records (multi-customer lookups batch into a single `catalog` partition `ARRAY_CONTAINS` query).
- **Native Optimistic Concurrency (`_etag` → HTTP `412`):**
  - `AzureCosmosStore.update_incident_status` enforces `MatchConditions.IfNotModified` on `replace_item`, verified live against the Docker Cosmos DB Emulator (S4 PASS, `212.25 ms`), catching HTTP `412` without a post-conflict re-read for `actual_etag`.
  - `OntologyMcpTools` returns a structured conflict payload (`{"status": "conflict", "http_status": 412, "hint": ...}`) so `SupportAgent` re-reads fresh context and retries safely instead of silently overwriting concurrent agent work.
- **Resilient $0 LLM Stack (`Gemini` → `Ollama` Fallback):**
  - `SupportAgent` injects `ontology://schema` into the system prompt, executes bounded MCP tool-calling loops, and pairs `GeminiLLMClient` (`gemini-3.5-flash-lite`) with `OllamaLLMClient` (`gemma4:e4b`) via `FallbackLLMClient` (verified live on Case 1: `2.17 s` end-to-end on Gemini with `0.13 ms` store time; automatic Ollama fallback verified when primary fails).

---

## 4. Limitations & Caveats

- **Analytics boundary (Scenarios 9–12):** Operational NoSQL excels at targeted `incident_id`/`service_id` lookups and concurrency-safe writes (`56–215 ms` live), whereas global scans (modeled at `~90 RU` on just 60 incidents in `LocalCosmosStore`) fan out across every partition, scale linearly in RU cost with dataset size in cloud Cosmos DB, and lack certified SQL, column-level PII masking, and Unity Catalog lineage.
- **Emulator vs. Cloud Latency & RU Metering:** Live Docker Emulator latencies (`36.15–215.27 ms` total per multi-call scenario, ~10–15 ms per HTTP gateway round-trip) validate real wire serialization, `/pk` routing, and HTTP `412` `_etag` enforcement, while the vNext Linux preview engine reports nominal `1.0 RU` per request rather than production Cosmos DB storage/index RU billing.
- **Reproducing Live:** See [operational-setup.md](./operational-setup.md) for step-by-step instructions (`docker compose up -d`, `.env` configuration, `scripts/run_operational_demo.py --scorecard --backend cosmos`, and Data Explorer at `http://localhost:1234`).
