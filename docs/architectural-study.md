# Ontology as Agent Memory: Operational vs. Governed Architecture

**Author:** dveduard | **Reviewers:** NONE  
**Status:** Approved | **References:** [Ontology Schema](./ontology-schema.md) · [Evaluation Benchmark](./evaluation-benchmark.md)

---

## 1. Context, Goals & Non-Goals

Flat chat history and vector-only RAG break down for enterprise agents: unstructured text chunks cannot enforce live state consistency, traverse multi-hop entity relationships, or provide audit lineage and access control. Modeling memory as a **shared domain ontology** solves grounding, but exposes the classic **OLTP vs. OLAP** split in agent memory: an active agent needs millisecond reads and frequent small writes (*operational speed/mutability*), while reporting and auditing require columnar scans, ACID history, lineage, and certified metrics (*governed analytical trust*).

- **Goals:** Design and benchmark an **Operational** architecture (**Azure Cosmos DB + MCP**) against a **Governed** architecture (**Databricks + Unity Catalog + AI/BI Genie**) over a shared Enterprise IT / Support Ops domain, using \$0 reproducible prototypes.
- **LLM Stack:** Operational agent uses the **Gemini API free tier** (best available free-tier model) with local **Ollama** as an offline fallback; Databricks AI/BI Genie uses its built-in managed LLM.
- **Non-Goals:** Production multi-region Azure deployment, implementing live bidirectional Change Data Capture (CDC) between both stores, or benchmarking LLM model quality independently of the memory layer.

---

## 2. Proposed Architecture

### Option A — Operational Memory (Azure Cosmos DB + MCP)

```mermaid
flowchart LR
    SRC["Operational Sources (Tickets, CMDB, Runbooks)"] --> ING["Ingestion Pipeline"]
    ING --> COSMOS["Azure Cosmos DB (NoSQL JSON + Vector)"]
    COSMOS <--> MCP["MCP Server (Typed Read/Write Tools)"]
    MCP <--> AGENT["LLM Agent (Gemini Free Tier / Ollama)"]
```

- **Strength:** Millisecond point lookups, concurrency-safe live writes (optimistic concurrency via `_etag`), and clean decoupling via Model Context Protocol (MCP) tools and resources.
- **Zero-cost prototype:** Local Azure Cosmos DB Docker Emulator + Python MCP server (`fastmcp` + `azure-cosmos`).

### Option B — Governed Memory (Databricks + Unity Catalog + Genie)

```mermaid
flowchart LR
    SRC["Operational Sources (Tickets, CMDB, Runbooks)"] --> DELTA["Medallion Delta Lake (Bronze, Silver, Gold)"]
    DELTA --> UC["Unity Catalog (Metadata, Tags, Lineage, ACLs)"]
    UC --> GENIE["AI/BI Genie Space (Instructions + Certified SQL)"]
    GENIE <--> USER["Agent / SRE Analyst"]
```

- **Strength:** Curated ACID ontology tables in Gold, centralized governance (canonical descriptions, row/column ACLs, lineage) in Unity Catalog, and auditable natural-language-to-SQL answers in Genie.
- **Zero-cost prototype:** Databricks Free Edition (Serverless SQL, Unity Catalog, Genie), with local DuckDB + Delta Lake as fallback.

### Synthesis — Hybrid Enterprise Pattern

```mermaid
flowchart LR
    AGENT["LLM Agent"] <--> MCP["MCP Server"]
    MCP <--> COSMOS["Cosmos DB (Hot Operational)"]
    COSMOS -->|Change Feed CDC| DELTA["Databricks + Unity Catalog"]
    DELTA --> GENIE["AI/BI Genie (Governed Analytical)"]
```

---

## 3. Alternatives & Trade-Offs

| Dimension | Operational (Cosmos DB + MCP) | Governed (Databricks + Genie) |
| :--- | :--- | :--- |
| **Latency** | Milliseconds (single-partition reads) | Seconds (SQL warehouse + NL-to-SQL) |
| **Live Writes** | Native (`_etag` concurrency, upserts) | Poor fit (batch/micro-batch columnar commits) |
| **Analytics** | Expensive cross-partition scans; weak BI semantics | Native strength (columnar Delta + certified SQL) |
| **Governance** | App-enforced (MCP tools + Cosmos RBAC) | Platform-native (Unity Catalog ACLs + lineage) |
| **CAP / PACELC** | Tunable (default Session: PA/EL) | ACID snapshot isolation (CP/EC) |
| **Cost Driver** | Request Units (RU/s; penalizes full scans) | Compute DBUs (penalizes tiny frequent writes) |
| **GCP Equivalent** | Firestore / Spanner Graph + Cloud Run MCP | BigQuery + Dataplex + Conversational Analytics |

**Verdict:** Neither architecture covers the full agent lifecycle alone. Use **Cosmos DB + MCP** for the real-time operational loop and stream mutations via **Change Feed (CDC)** into **Databricks + Genie** for governed analytical memory.

---

## 4. Risks & Limitations

- **Emulator vs. Cloud:** Local Cosmos DB Emulator validates SDK, partition design, and MCP contracts, but not multi-region latency or production RU throttling.
- **Free Edition variance:** Databricks Free Edition uses shared serverless compute with cold-start variance; analytical latency will be interpreted qualitatively (order-of-magnitude).
- **Synthetic dataset:** A controlled synthetic Enterprise IT dataset ensures deterministic ground truth, though real CMDBs have noisier entity resolution.

## 5. Open Questions

- **Q1:** Should the Build phase test vector search inside the Cosmos DB Emulator or keep symptom matching structured/BM25 to avoid emulator vector-index limitations?
  - **A1 (Resolved):** Start with **vector search** for runbook/symptom matching in the Operational prototype, extending to **hybrid BM25 + vector** if precision/recall on exact error codes requires it.
- **Q2:** Which LLM should power the Operational (MCP) agent under a \$0 budget?
  - **A2 (Resolved):** Use the **Gemini API free tier** (best available free-tier model) with local **Ollama** as an offline fallback; Databricks AI/BI Genie uses its built-in managed LLM.
