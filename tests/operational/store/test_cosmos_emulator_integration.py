"""Opt-in live integration test against the Docker Azure Cosmos DB Emulator.

Run manually after starting `docker compose up -d` and setting:
  COSMOS_EMULATOR_TEST=1
  COSMOS_ENDPOINT=http://localhost:8081
  COSMOS_KEY=<local emulator key>
"""

from __future__ import annotations

import os

import pytest

from agent_memory.data.generator import DEFAULT_REFERENCE_TIME, generate_dataset
from agent_memory.data.ground_truth import GroundTruthConfig, compute_ground_truth
from agent_memory.eval import ScenarioStatus, evaluate_operational
from agent_memory.operational.store import AzureCosmosStore

_RUN_LIVE_EMULATOR = os.environ.get("COSMOS_EMULATOR_TEST") == "1"


@pytest.mark.skipif(
    not _RUN_LIVE_EMULATOR,
    reason="Set COSMOS_EMULATOR_TEST=1 with Docker Cosmos Emulator running.",
)
def test_live_cosmos_emulator_passes_operational_evaluator() -> None:
    endpoint = os.environ.get("COSMOS_ENDPOINT", "http://localhost:8081")
    key = os.environ.get("COSMOS_KEY", "")
    if not key:
        pytest.fail("COSMOS_KEY must be set when COSMOS_EMULATOR_TEST=1")

    store = AzureCosmosStore.from_connection(
        endpoint,
        key,
        database_name=os.environ.get("COSMOS_DATABASE", "agent_memory_test"),
        container_name=os.environ.get("COSMOS_CONTAINER", "ontology_test"),
        connection_verify=False,
    )
    dataset = generate_dataset()
    cfg = GroundTruthConfig(reference_time=DEFAULT_REFERENCE_TIME)
    gt = compute_ground_truth(dataset, cfg)

    store.load_dataset(dataset, DEFAULT_REFERENCE_TIME)
    results = evaluate_operational(store, gt, cfg)

    assert all(r.status is ScenarioStatus.PASS for r in results[:8])
    assert all(r.status is ScenarioStatus.UNSUPPORTED for r in results[8:])
