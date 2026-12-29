# Operational Memory Setup & Run Guide (Cosmos DB + MCP + Agent)

Run the Operational Memory track (**Option A**) at **$0** in three progressively richer modes — from zero-dependency offline verification to live **Gemini / Ollama** tool-calling over the **Docker Azure Cosmos DB Emulator**.

```text
Prompt / CLI (scripts/run_operational_demo.py)
  │
  ▼
SupportAgent  ──▶  Gemini API (primary) ──fallback──▶ Local Ollama (gemma4:e4b)
  │  MCP tool calls (get_incident_context, traverse_dependencies,
  │                  find_runbooks, log_agent_action, update_incident_status)
  ▼
OntologyMcpTools  ──▶  OntologyStore (controlled by ONTOLOGY_STORE_BACKEND in .env)
                         ├── local  → LocalCosmosStore  (in-memory /pk + _etag mirror)
                         └── cosmos → AzureCosmosStore  (Docker Cosmos DB Emulator or Azure)
```

---

## 1. Prerequisites

- **Python 3.11+** (`pytest>=8.0` for running the test suite)
- *(For live LLM)* A free **Google AI Studio** API key (`GEMINI_API_KEY`) and/or **Ollama** installed locally
- *(For real Cosmos DB)* **Docker Desktop** running locally

From the repository root, install optional runtime SDKs as needed:

```powershell
# For live Gemini agent:
python -m pip install google-genai

# For real Azure Cosmos DB (Docker Emulator or Cloud) + standalone MCP server:
python -m pip install "azure-cosmos>=4.9" fastmcp
```

*(On Windows, if `python` is blocked by an App Execution Alias, use your full interpreter path, e.g. `C:\Users\<user>\AppData\Local\Python\pythoncore-3.14-64\python.exe`.)*

---

## 2. Configure `.env` (Repository Root)

Copy `.env.example` to `.env` in the **repository root** (`.env` is git-ignored so keys are never committed):

```powershell
Copy-Item .env.example .env
```

### Mode A — Local In-Memory Cosmos Mirror (No Docker Needed)

```dotenv
# Operational LLM (Gemini free tier primary, local Ollama fallback)
GEMINI_API_KEY=AIzaSy_YOUR_KEY_FROM_AI_STUDIO
GEMINI_MODEL=gemini-3.5-flash-lite
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=gemma4:e4b

# Operational Store
ONTOLOGY_STORE_BACKEND=local
COSMOS_ENDPOINT=http://localhost:8081
COSMOS_KEY=
COSMOS_DATABASE=agent_memory
COSMOS_CONTAINER=ontology
```

### Mode B — Real Azure Cosmos DB Docker Emulator

Change `ONTOLOGY_STORE_BACKEND=cosmos` and paste Microsoft's public well-known Linux Emulator account key from [Azure Cosmos DB Linux Emulator docs](https://learn.microsoft.com/en-us/azure/cosmos-db/emulator-linux) into `COSMOS_KEY`:

```dotenv
ONTOLOGY_STORE_BACKEND=cosmos
COSMOS_ENDPOINT=http://localhost:8081
COSMOS_KEY=<well-known-emulator-account-key-from-microsoft-docs>
COSMOS_DATABASE=agent_memory
COSMOS_CONTAINER=ontology
# COSMOS_CONNECTION_VERIFY=false  # Only needed if using an HTTPS self-signed emulator
```

### Getting the LLM Credentials ($0)

1. **Gemini API Key (Primary):**
   - Sign in at [Google AI Studio API Keys](https://aistudio.google.com/apikey), click **Create API key**, and paste it into `GEMINI_API_KEY` in `.env`.
2. **Local Ollama Fallback (Optional):**
   - Install Ollama from [ollama.com/download](https://ollama.com/download) and pull the fallback model:
     ```powershell
     ollama pull gemma4:e4b
     ```
   - When `--llm auto` (the default) is used, `FallbackLLMClient` calls Gemini first and seamlessly switches to local Ollama if Gemini fails or hits rate limits.

---

## 3. Start the Docker Cosmos DB Emulator *(Mode B Only)*

Skip this section if using `ONTOLOGY_STORE_BACKEND=local`.

```powershell
# 1. Start the local Cosmos DB Linux Emulator (API :8081, Data Explorer :1234)
docker compose up -d

# 2. Wait until STATUS shows (healthy)
docker compose ps
```

- Open the **Cosmos DB Data Explorer** in your browser at **`http://localhost:1234`** after running any command below to inspect the `agent_memory` database, `ontology` container, polymorphic `/pk` partitions (`inc-*`, `svc-*`, `catalog`), and real `_etag` fields.
- To stop and clean up the container when finished:
  ```powershell
  docker compose down -v
  ```

---

## 4. Run the Operational Demo CLI

`scripts/run_operational_demo.py` automatically loads `.env` and adds `src/` to `sys.path` — no manual `PYTHONPATH` or shell exports required.

```powershell
# Show active .env settings (secrets redacted) and all 8 saved demo cases
python scripts/run_operational_demo.py --list

# Run the 12-scenario benchmark evaluator (8/12 PASS on Cat A+B, 4 UNSUPPORTED on Cat C)
python scripts/run_operational_demo.py --scorecard

# Run any curated presentation case (#1–#8 from src/agent_memory/operational/demo_prompts.json)
python scripts/run_operational_demo.py --case 1   # Cat A: P1 incident triage & SLA check
python scripts/run_operational_demo.py --case 3   # Cat A: Live MITIGATE write + _etag transition
python scripts/run_operational_demo.py --case 7   # Cat A+B: Multi-tool end-to-end workflow
python scripts/run_operational_demo.py --case 8   # Cat C: Intentional BI boundary (hands off to Option B)

# Ask any custom live question
python scripts/run_operational_demo.py --prompt "Which active incidents are breaching SLA?"
```

### Useful CLI Overrides

| Flag | Values | Purpose |
| :--- | :--- | :--- |
| `--backend` | `local`, `cosmos` | Override `ONTOLOGY_STORE_BACKEND` from `.env` for a single run |
| `--llm` | `auto`, `gemini`, `ollama` | Choose fallback (`auto`), Gemini only, or local Ollama only |
| `--env` | `<path>` | Load a custom `.env` file (fails fast if missing) |
| `--seed` | `<int>` (default `42`) | Override the deterministic synthetic dataset seed |

---

## 5. Run Tests & Standalone MCP Server

### Offline Unit & Contract Test Suite (726+ tests, ~2s)

```powershell
$env:PYTHONPATH = "src"
python -m pytest --basetemp=.pytest_cache/tmp
```

*(Covers both `LocalCosmosStore` and `AzureCosmosStore` across the same 87-test contract suite, plus MCP, Agent, Evaluator, and CLI tests.)*

### Live Docker Cosmos DB Emulator Integration Test (Opt-in)

With `docker compose up -d` healthy and `COSMOS_KEY` set in `.env` (loaded automatically via `load_operational_config()` into isolated `agent_memory_test` / `ontology_test`):

```powershell
$env:PYTHONPATH = "src"
$env:COSMOS_EMULATOR_TEST = "1"
python -m pytest tests/operational/store/test_cosmos_emulator_integration.py -v --basetemp=.pytest_cache/tmp
```

*(Override the test database/container with `COSMOS_TEST_DATABASE` and `COSMOS_TEST_CONTAINER`; the demo `COSMOS_DATABASE`/`COSMOS_CONTAINER` is never touched.)*

### Standalone FastMCP Server

```powershell
$env:PYTHONPATH = "src"
python -m agent_memory.operational.mcp.server
```

---

## 6. Troubleshooting

- **`404 NOT_FOUND` on Gemini model:** Ensure `GEMINI_MODEL=gemini-3.5-flash-lite` is set in `.env` (older `gemini-2.5-flash` is deprecated for new API keys).
- **Slow first run (~40s) showing `Model: gemma4:e4b`:** Gemini failed and `FallbackLLMClient` fell back to local Ollama. Re-run with `--llm gemini` to inspect the exact Gemini error message.
- **Docker emulator image tag not found:** Override the pinned tag in `docker-compose.yml` with `$env:COSMOS_EMULATOR_TAG = "vnext-preview"; docker compose up -d`.
- **Windows pytest teardown `PermissionError` on `%TEMP%\pytest-of-<user>`:** Pass `--basetemp=.pytest_cache/tmp` (or delete the stale Admin-created temp directory once).
- **Editing saved demo prompts:** All 8 prompts live in [`src/agent_memory/operational/demo_prompts.json`](../src/agent_memory/operational/demo_prompts.json) and can be edited without touching Python code.
