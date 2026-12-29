"""Opt-in live integration test against the Docker Azure Cosmos DB Emulator.

Run manually after starting `docker compose up -d` and setting:
  COSMOS_EMULATOR_TEST=1

Loads `COSMOS_ENDPOINT` and `COSMOS_KEY` from `.env` + environment variables
via `load_operational_config()`, and writes only to isolated
`COSMOS_TEST_DATABASE` / `COSMOS_TEST_CONTAINER` (defaulting to
`agent_memory_test` / `ontology_test`) so the demo container is untouched.
"""

from __future__ import annotations

import os

import pytest

from agent_memory.data.generator import DEFAULT_REFERENCE_TIME, generate_dataset
from agent_memory.data.ground_truth import GroundTruthConfig, compute_ground_truth
from agent_memory.eval import ScenarioStatus, evaluate_operational
from agent_memory.operational.config import load_operational_config
from agent_memory.operational.store import AzureCosmosStore

_RUN_LIVE_EMULATOR = os.environ.get("COSMOS_EMULATOR_TEST") == "1"
_DEFAULT_TEST_DATABASE = "agent_memory_test"
_DEFAULT_TEST_CONTAINER = "ontology_test"


@pytest.mark.skipif(
    not _RUN_LIVE_EMULATOR,
    reason="Set COSMOS_EMULATOR_TEST=1 with Docker Cosmos Emulator running.",
)
def test_live_cosmos_emulator_passes_operational_evaluator() -> None:
    # Allow empty COSMOS_KEY here so the guard below reports via pytest.fail.
    cfg = load_operational_config(backend_override="local")
    if not cfg.cosmos_key:
        pytest.fail(
            "COSMOS_KEY must be set in .env or environment when "
            "COSMOS_EMULATOR_TEST=1"
        )

    database = (
        os.environ.get("COSMOS_TEST_DATABASE", "").strip()
        or _DEFAULT_TEST_DATABASE
    )
    container = (
        os.environ.get("COSMOS_TEST_CONTAINER", "").strip()
        or _DEFAULT_TEST_CONTAINER
    )
    store = AzureCosmosStore.from_connection(
        cfg.cosmos_endpoint,
        cfg.cosmos_key,
        database_name=database,
        container_name=container,
        connection_verify=False,
    )
    dataset = generate_dataset()
    gt_cfg = GroundTruthConfig(reference_time=DEFAULT_REFERENCE_TIME)
    gt = compute_ground_truth(dataset, gt_cfg)

    store.load_dataset(dataset, DEFAULT_REFERENCE_TIME)
    results = evaluate_operational(store, gt, gt_cfg)

    assert all(r.status is ScenarioStatus.PASS for r in results[:8])
    assert all(r.status is ScenarioStatus.UNSUPPORTED for r in results[8:])
