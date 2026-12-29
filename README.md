# Ontology as Agent Memory: Operational Architecture (Azure Cosmos DB + MCP) vs. Governed Architecture (Databricks + Genie)

## Project Documentation

- [Architectural Study](docs/architectural-study.md) — One-page overview: problem, operational vs. governed architectures, trade-offs, and verdict.
- [Ontology Schema](docs/ontology-schema.md) — Shared Enterprise IT ontology (`erDiagram`), memory layers with access patterns, and MCP interface contract.
- [Evaluation Benchmark](docs/evaluation-benchmark.md) — Synthetic dataset spec, 12 benchmark scenarios, and scoring metrics.
- [Software Architecture](docs/software-architecture.md) — Functional module diagram, `Protocol` boundaries, and SRP package layout.
- [Databricks Free Edition Setup](databricks/README.md) — Governed track Unity Catalog SQL, Medallion Delta tables, and AI/BI Genie Space instructions.
- [Governed Evaluation Results](docs/governed-results.md) — Live Databricks + Genie benchmark latency, accuracy, instruction ablation, and Unity Catalog lineage.
- [Operational Memory Setup](docs/operational-setup.md) — Step-by-step guide to run the Operational track (local mirror, Gemini/Ollama agent, and Docker Cosmos DB Emulator).
- [Operational Evaluation Results](docs/operational-results.md) — Cosmos DB + MCP benchmark scorecard, RU breakdown, `_etag` 412 concurrency, and side-by-side comparison.
- [Cosmos DB Local Emulator](docker-compose.yml) — Zero-cost Docker setup for the Azure Cosmos DB Linux Emulator.

## Project Requirements (Cloud Computing · Master 2026–2027)

Extracted from [Proces_finalizare_curs_Cloud_Computing_2026_2027.pdf](./Proces_finalizare_curs_Cloud_Computing_2026_2027.pdf).

### Required Components

- **Architectural Study:** `problem → requirements → services → trade-offs`. Design before implementation, with coherent service choices and justified trade-offs.
- **Project / Prototype:** A **Data + AI** solution (local or Cloud experiment) with working evidence along the path `Problem → Data → Architecture → AI → Measurement`.
- **Defense:** `explain → demonstrate → answer → defend decisions`.

### Minimum Deliverables

- **Architectural diagram** (end-to-end flow: sources, storage, processing, AI, application / consumers)
- **Working notebook / source code**
- **Results & evaluation** (concrete measurement, e.g., test questions / scenarios + analysis of results)
- **Limitations & trade-offs** clearly documented and justified

### Principles & Accepted Alternatives

- Full Azure deployment is **not** required — the focus is on understanding, designing, building, and justifying a Cloud Data + AI solution rather than Cloud spend.
- **Accepted alternatives:** local prototype, emulator, notebook, partially executable diagram, or demonstration using free-tier services.

### Recommended Workflow

1. **Design** — architectural study
2. **Build** — project / prototype
3. **Defend** — project defense
4. **Complete** — submit milestones, incorporate feedback to improve the project, and finalize the course portfolio
