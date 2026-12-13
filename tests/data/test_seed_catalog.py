"""Behavior-matrix unit tests for the JSON-backed Enterprise IT seed catalog."""

import json
from pathlib import Path

import pytest

from agent_memory.data.seed_catalog import DEFAULT_CATALOG_PATH, load_seed_catalog


def _write_catalog(tmp_path: Path, payload: dict[str, object]) -> Path:
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


class TestLoadSeedCatalog:
    def test_loads_default_catalog_with_expected_benchmark_counts(self) -> None:
        catalog = load_seed_catalog()

        assert len(catalog.slas) == 3
        assert len(catalog.customers) == 15
        assert len(catalog.services) == 12
        assert len(catalog.failure_modes) == 6
        assert len(catalog.subscriptions) > 0
        assert len(catalog.service_dependencies) > 0
        assert len(catalog.novel_root_causes) == 3

    def test_default_dependency_graph_is_acyclic_and_rooted_at_svc_auth(self) -> None:
        catalog = load_seed_catalog()
        adjacency: dict[str, list[str]] = {}
        for dep in catalog.service_dependencies:
            adjacency.setdefault(dep.service_id, []).append(dep.depends_on_service_id)

        state: dict[str, int] = {}

        def has_cycle(node: str) -> bool:
            state[node] = 1
            for neighbor in adjacency.get(node, ()):
                if state.get(neighbor) == 1:
                    return True
                if state.get(neighbor, 0) == 0 and has_cycle(neighbor):
                    return True
            state[node] = 2
            return False

        assert not any(has_cycle(node) for node in list(adjacency))
        assert any(
            dep.depends_on_service_id == "svc-auth"
            for dep in catalog.service_dependencies
        )

    def test_raises_when_catalog_file_is_missing(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_seed_catalog(tmp_path / "missing.json")

    def test_rejects_service_with_unknown_sla(self, tmp_path: Path) -> None:
        raw = json.loads(DEFAULT_CATALOG_PATH.read_text(encoding="utf-8"))
        raw["services"][0]["sla_id"] = "sla-unknown"

        with pytest.raises(ValueError, match="unknown sla_id"):
            load_seed_catalog(_write_catalog(tmp_path, raw))

    def test_rejects_subscription_with_unknown_service(self, tmp_path: Path) -> None:
        raw = json.loads(DEFAULT_CATALOG_PATH.read_text(encoding="utf-8"))
        raw["tier_subscriptions"]["Enterprise"].append("svc-unknown")

        with pytest.raises(ValueError, match="unknown service_id"):
            load_seed_catalog(_write_catalog(tmp_path, raw))

    def test_rejects_dependency_with_unknown_service(self, tmp_path: Path) -> None:
        raw = json.loads(DEFAULT_CATALOG_PATH.read_text(encoding="utf-8"))
        raw["service_dependencies"].append(
            {"service_id": "svc-auth", "depends_on_service_id": "svc-unknown"}
        )

        with pytest.raises(ValueError, match="unknown service_id"):
            load_seed_catalog(_write_catalog(tmp_path, raw))

    def test_rejects_empty_novel_root_causes(self, tmp_path: Path) -> None:
        raw = json.loads(DEFAULT_CATALOG_PATH.read_text(encoding="utf-8"))
        raw["novel_root_causes"] = []

        with pytest.raises(ValueError, match="novel_root_causes"):
            load_seed_catalog(_write_catalog(tmp_path, raw))
