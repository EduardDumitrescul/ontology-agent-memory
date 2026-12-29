# Operational Architecture — Evaluation Results

**Track:** Operational (Azure Cosmos DB NoSQL + FastMCP + Gemini / Ollama Agent)
**Backends Verified:** `LocalCosmosStore` (in-memory `/pk` mirror) · `AzureCosmosStore` (`azure-cosmos` NoSQL adapter, verified offline against `FakeCosmosContainer`; Docker Emulator setup in `docker-compose.yml`)
**Dataset:** Deterministic seed `42`, `reference_time = 2026-12-01T12:00:00Z` (15 customers, 3 SLAs, 12 services, 65 subscriptions, 13 DAG edges, 20 runbooks, 60 incidents, 121 agent actions)

---

## 1. Summary & Side-by-Side Comparison

| Stack | Cat A (S1–S4) | Cat B (S5–S8) | Cat C (S9–S12) | Total | Typical Store Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Operational** (`LocalCosmosStore` + MCP) | **4 / 4 PASS** | **4 / 4 PASS** | 4 UNSUPPORTED | **8 / 12 PASS** | `0.07–0.80 ms` (in-mem) |
| **Operational** (`AzureCosmosStore` adapter, offline fake) | **4 / 4 PASS** *(offline fake)* | **4 / 4 PASS** *(offline fake)* | 4 UNSUPPORTED | **8 / 12 PASS** *(offline fake)* | Context reads `~8.0 RU (offline fake)` |
| **Governed** (Databricks + Genie, [governed-results.md](./governed-results.md)) | 2 / 4 PASS *(S3, S4 UNSUP)* | **4 / 4 PASS** | **4 / 4 PASS** | **10 / 12 PASS** | `203 ms – 2.04 s` SQL + `~5–8 s` Genie |
| **Hybrid Pattern** *(projected union; CDC not implemented)* | Projected 4 / 4 | Projected 4 / 4 | Projected 4 / 4 | **Projected 12 / 12** | Hot loop in ms · BI in s |

Both Operational backends (`LocalCosmosStore` and `AzureCosmosStore`) pass the exact same **87-test contract suite** and **12-scenario evaluator** (`evaluate_operational`) 1:1.

---

## 2. Per-Scenario Results (`evaluate_operational`, `seed=42`)

| # | Category | Scenario | Status | Local Latency | Local RU | Azure Fake RU | Access Pattern |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| 1 | A | Active P1 context lookup | **PASS** | `0.25 ms` | `5.5 RU` | `8.0 RU` | Single-partition MCP point reads + batched catalog customer lookup (`pk = inc-002`, `svc-gateway`, `catalog`) |
| 2 | A | SLA response status check | **PASS** | `0.69 ms` | `91.0 RU` | `114.1 RU` | Active incident scan + per-incident MCP context checks |
| 3 | A | Log `MITIGATE` & transition `inc-003` | **PASS** | `0.49 ms` | `21.0 RU` | `28.5 RU` | Native MCP write + `_etag` rotation (`OPEN → MITIGATED`) |
| 4 | A | Concurrent `_etag` update (`412`) | **PASS** | `0.39 ms` | `21.5 RU` | `30.5 RU` | Native `If-Match` HTTP `412 Precondition Failed` conflict |
| 5 | B | Downstream `svc-auth` & Enterprise impact | **PASS** | `0.80 ms` | `82.5 RU` | `100.6 RU` | MCP BFS over denormalized `depended_on_by` + batched catalog lookup |
| 6 | B | Upstream resolved runbooks (`svc-checkout`) | **PASS** | `0.59 ms` | `79.5 RU` | `97.6 RU` | MCP BFS over denormalized `depends_on` + incident lookup |
| 7 | B | Action outcomes (`Token cache exhaustion`) | **PASS** | `0.10 ms` | `89.5 RU` | `105.1 RU` | Cross-partition `Incident` scan + per-partition action fetch + Python `Counter` |
| 8 | B | Uncovered Tier-0 services | **PASS** | `0.07 ms` | `91.4 RU` | `180.2 RU` | Cross-partition `Service` + `P1 Incident` scan + app-side ranking |
| 9 | C | 30-day MTTR by criticality | **UNSUPPORTED** | `—` | `—` | `—` | No certified SQL analytical views or columnar scan engine |
| 10 | C | SLA breach rate by customer tier | **UNSUPPORTED** | `—` | `—` | `—` | No cross-entity tier SLA joins or governed metric definitions |
| 11 | C | Top 3 P1 services & root causes | **UNSUPPORTED** | `—` | `—` | `—` | No governed BI ranking or deterministic certified SQL views |
| 12 | C | 90-day escalations by owner team | **UNSUPPORTED** | `—` | `—` | `—` | No columnar 90-day action scans or Unity Catalog lineage |

---

## 3. Operational Architecture Highlights

- **Single-Container Polymorphic Partitioning (`/pk`):**
  - `pk = incident_id` co-locates `Incident` and its `AgentAction` log → point context reads (`5.5 RU` local / `8.0 RU` offline fake) and single-partition writes with zero cross-partition overhead.
  - `pk = service_id` co-locates denormalized `Service` adjacency lists (`depends_on`, `depended_on_by`, `subscribed_customer_ids`) with embedded `Runbook` documents → single-partition hybrid vector + lexical search.
  - `pk = "catalog"` stores small, cacheable `Customer`, `SLA`, and `Metadata` records (multi-customer lookups batch into a single `catalog` partition `ARRAY_CONTAINS` query).
- **Native Optimistic Concurrency (`_etag` → HTTP `412`):**
  - `AzureCosmosStore.update_incident_status` enforces `MatchConditions.IfNotModified` on `replace_item`, catching HTTP `412` without a post-conflict re-read for `actual_etag`.
  - `OntologyMcpTools` returns a structured conflict payload (`{"status": "conflict", "http_status": 412, "hint": ...}`) so `SupportAgent` re-reads fresh context and retries safely instead of silently overwriting concurrent agent work.
- **Resilient $0 LLM Stack (`Gemini` → `Ollama` Fallback):**
  - `SupportAgent` injects `ontology://schema` into the system prompt, executes bounded MCP tool-calling loops, and pairs `GeminiLLMClient` (`gemini-3.5-flash-lite`) with `OllamaLLMClient` (`gemma4:e4b`) via `FallbackLLMClient`.

---

## 4. Limitations & Caveats

- **Analytics boundary (Scenarios 9–12):** Operational NoSQL excels at targeted `incident_id`/`service_id` lookups (`5.5–21.5 RU`), but global scans (already visible in S7–S8 at `~90 RU` on just 60 incidents) fan out across every partition, scale linearly in RU cost with dataset size, and lack certified SQL, column-level PII masking, and Unity Catalog lineage.
- **Local vs. Live Cloud Latency:** Sub-millisecond latencies above reflect in-memory `LocalCosmosStore` execution (analogous to `0.06–0.21 ms` for Option B's local SQLite mirror). Running against the local Docker Cosmos DB Emulator (`docker compose up -d`) or cloud Azure Cosmos DB adds single-digit millisecond network/gateway RTT, while live Gemini/Ollama tool-calling adds LLM inference time per turn.
- **Reproducing Live with Docker Emulator:**
  1. Start the emulator: `docker compose up -d` (wait for `docker compose ps` to report `healthy` via its internal `:8080/ready` probe; API listens on `http://localhost:8081`, Data Explorer on `http://localhost:1234`).
  2. Copy `.env.example` to `.env`, set `COSMOS_KEY` (from Microsoft's Cosmos DB Linux Emulator docs) and `GEMINI_API_KEY` (or run Ollama locally).
  3. Install optional SDKs: `pip install "azure-cosmos>=4.9" fastmcp google-genai`.
