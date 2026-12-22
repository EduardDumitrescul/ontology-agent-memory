# Software & Module Architecture

**Author:** dveduard | **Reviewers:** NONE  
**Status:** Approved | **References:** [Architectural Study](./architectural-study.md) · [Ontology Schema](./ontology-schema.md) · [Evaluation Benchmark](./evaluation-benchmark.md)

---

## 1. Context, Goals & Non-Goals

Before scaffolding Python code, we need crisp module boundaries so both architectures (Operational and Governed) share the exact same domain models and evaluation harness without leaking vendor SDKs (Cosmos DB, Gemini, Ollama, Databricks) into core business logic or tests.

- **Goals:** Define SRP Python packages, dependency direction (domain at the center, adapters at the edges), and explicit `Protocol` interfaces so every component is testable with lightweight in-memory fakes.
- **Non-Goals:** Microservice deployment topology, web UI/frontend, or production authentication/secrets management beyond `.env` loading.

---

## 2. Proposed Architecture

```mermaid
flowchart TB
    ONT["Ontology & Dataset (Models, Synthetic Generator, Ground Truth)"]
    MEM_OPS["Operational Memory (Cosmos Store & Vector Search)"]
    MCP["Agent Tool Interface (MCP Server)"]
    AGENT["Support Agent (Gemini / Ollama)"]
    MEM_GOV["Governed Memory (Medallion Pipeline & Certified SQL)"]
    GENIE["Analytics & Governance (Unity Catalog & Genie)"]
    EVAL["Benchmark Runner (12-Scenario Evaluator & Report)"]

    MEM_OPS --> ONT
    MCP --> MEM_OPS
    AGENT --> MCP
    MEM_GOV --> ONT
    GENIE --> MEM_GOV
    EVAL --> ONT
    EVAL --> AGENT
    EVAL --> GENIE
```

### Functional Modules (SRP)

- **Ontology & Dataset** *(`src/agent_memory/data/`)* — Immutable (`frozen=True`) domain models matching [Ontology Schema](./ontology-schema.md), deterministic synthetic generator (JSON + CSV), and ground-truth expectations. Zero cloud/LLM dependencies.
- **Operational Memory** *(`src/agent_memory/operational/store/`)* — `OntologyStore` & `EmbeddingProvider` protocols with drop-in local Cosmos-compatible (`_etag` `412`, partition routing, vector search) and `azure-cosmos` backends.
- **Agent Tool Interface** *(`src/agent_memory/operational/mcp/`)* — FastMCP server exposing the 6 typed read/write tools and `ontology://schema` resource over `OntologyStore`.
- **Support Agent** *(`src/agent_memory/operational/agent/`)* — `LLMClient` protocol with Gemini free-tier primary and local Ollama (`gemma4:e4b`) fallback, invoking tools via MCP.
- **Governed Memory & Analytics** *(`src/agent_memory/governed/`)* — Bronze → Silver → Gold transforms, certified SQL views, `GovernedRunner` protocol (local SQL runner + Databricks Free Edition / Unity Catalog / Genie export).
- **Benchmark Runner** *(`src/agent_memory/eval/`)* — Executes all 12 scenarios from [Evaluation Benchmark](./evaluation-benchmark.md) against both stacks and outputs latency, accuracy, concurrency, and governance metrics.
- **Test Suite** *(`tests/`)* — Mirrors the functional modules using DAMP, parameterized pytest suites and in-memory fakes.

---

## 3. Alternatives & Trade-Offs

| Dimension | Ports & Adapters (`Protocol` Boundaries — Chosen) | Direct SDK Calls in Scripts / Notebooks |
| :--- | :--- | :--- |
| **Testability** | Fast, deterministic offline pytest via fakes | Requires live Cloud / Emulator for every test |
| **Swapability** | Flip local store ↔ real Cosmos DB or Gemini ↔ Ollama via config | Rewrite query & agent code per backend |
| **Upfront Code** | Small extra layer (4 tiny `Protocol` classes) | Slightly faster initial scripting |

**Verdict:** Defining four tiny `Protocol` boundaries keeps each CL small, enforces SRP, and lets all unit tests and local demos run offline while preserving drop-in parity with real Azure Cosmos DB and Databricks Free Edition.

---

## 4. Risks & Limitations

- **Python 3.15 wheel availability:** Some compiled packages (e.g., `duckdb` or `deltalake`) may lack prebuilt wheels on Python 3.15.2; the local governed runner can fall back cleanly to Python's stdlib `sqlite3` while exporting pure SQL/Parquet/CSV for Databricks Free Edition.
- **Adapter drift:** Local Cosmos-compatible store must mirror `azure-cosmos` `_etag` and partition-key semantics closely; shared contract tests will guard both adapters.

## 5. Open Questions

- **Q1:** For local vector embeddings in `EmbeddingProvider`, should we use a zero-dependency deterministic local embedder for unit tests plus Gemini embeddings (or Ollama embeddings) for live runs?
  - **A1 (Resolved):** Yes — use a deterministic in-memory fake embedder for offline unit tests and **Gemini embeddings** (with local **Ollama** fallback) for live benchmark runs.
