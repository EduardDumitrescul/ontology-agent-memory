"""AzureCosmosStore-specific unit tests (RU headers, SDK boundary, eval parity)."""

from __future__ import annotations

import sys
import types
from typing import Any

import pytest
from helpers import BASE_TIME, make_mini_dataset
from operational.store.fake_cosmos import (
    CaseInsensitiveMapping,
    FakeCosmosContainer,
    FakeCosmosHttpError,
)

from agent_memory.data.generator import DEFAULT_REFERENCE_TIME, generate_dataset
from agent_memory.data.ground_truth import GroundTruthConfig, compute_ground_truth
from agent_memory.data.models import ActionType, IncidentStatus
from agent_memory.eval import ScenarioStatus, evaluate_operational
from agent_memory.operational.store import (
    AzureCosmosStore,
    ConcurrencyConflictError,
    EntityNotFoundError,
)


class _BadEmbedder:
    def __init__(self, *, dims: Any = 4, mode: str = "valid") -> None:
        self._dims = dims
        self.mode = mode

    @property
    def dimensions(self) -> Any:
        return self._dims

    def embed(self, text: str) -> tuple[float, ...]:
        _ = text
        if self.mode == "wrong_dims":
            return (1.0, 0.0)
        if self.mode == "nan":
            return (float("nan"), 0.0, 0.0, 0.0)
        return (1.0, 0.0, 0.0, 0.0)


class _ReplaceRaceContainer(FakeCosmosContainer):
    """Fake container that raises a configured HTTP status during replace_item."""

    def __init__(self, error_status: int) -> None:
        super().__init__()
        self._error_status = error_status

    def replace_item(
        self,
        item: str,
        body: dict[str, Any],
        *,
        etag: str,
        match_condition: Any,
    ) -> dict[str, Any]:
        _ = (body, etag, match_condition)
        raise FakeCosmosHttpError(
            self._error_status, f"Simulated {self._error_status} on {item}"
        )


class _MalformedHeaderContainer(FakeCosmosContainer):
    """Fake container returning non-numeric RU header values."""

    def _set_ru(self, ru: float) -> CaseInsensitiveMapping:
        _ = ru
        headers = CaseInsensitiveMapping({"X-MS-Request-Charge": "not-a-float"})
        self.client_connection.last_response_headers = headers
        return headers


class TestAzureCosmosStore:
    @pytest.mark.parametrize("bad_dims", [0, -4, True, False])
    def test_init_rejects_invalid_embedder_dimensions(self, bad_dims: Any) -> None:
        with pytest.raises(ValueError, match="embedder.dimensions"):
            AzureCosmosStore(
                FakeCosmosContainer(), embedder=_BadEmbedder(dims=bad_dims)
            )

    def test_failed_reload_preserves_existing_container_documents(self) -> None:
        container = FakeCosmosContainer()
        embedder = _BadEmbedder(mode="valid")
        store = AzureCosmosStore(container, embedder=embedder)
        store.load_dataset(make_mini_dataset(), BASE_TIME)
        prior_etag = store.get_incident_context("inc-breach").etag

        embedder.mode = "nan"
        with pytest.raises(ValueError, match="non-finite"):
            store.load_dataset(make_mini_dataset(), BASE_TIME)

        assert store.get_incident_context("inc-breach").etag == prior_etag

    @pytest.mark.parametrize(
        ("failure_mode", "match"),
        [("wrong_dims", "dims"), ("nan", "non-finite")],
    )
    def test_find_runbooks_rejects_corrupt_query_embedding(
        self, failure_mode: str, match: str
    ) -> None:
        embedder = _BadEmbedder(mode="valid")
        store = AzureCosmosStore(FakeCosmosContainer(), embedder=embedder)
        store.load_dataset(make_mini_dataset(), BASE_TIME)

        embedder.mode = failure_mode
        with pytest.raises(ValueError, match=match):
            store.find_runbooks("svc-core", "503")

    def test_fresh_store_instance_reads_persisted_reference_time_and_counts_ru(
        self,
    ) -> None:
        container = FakeCosmosContainer()
        writer = AzureCosmosStore(container)
        writer.load_dataset(make_mini_dataset(), BASE_TIME)

        reader = AzureCosmosStore(container)
        ctx = reader.get_incident_context("inc-breach")

        assert ctx.elapsed_min == pytest.approx(12.0)
        # Incident(1) + Meta(1) + Service(1) + SLA(1) + Customer(1) + Actions(2.5)
        assert ctx.metrics.ru_charge == pytest.approx(7.5)

    def test_uninitialized_container_raises_runtime_error_without_reference_time(
        self,
    ) -> None:
        container = FakeCosmosContainer()
        writer = AzureCosmosStore(container)
        writer.load_dataset(make_mini_dataset(), BASE_TIME)
        container.delete_item("Meta:reference_time", "catalog")

        reader = AzureCosmosStore(container)
        with pytest.raises(RuntimeError, match="reference_time"):
            reader.get_incident_context("inc-breach")

    def test_accumulates_case_insensitive_mapping_ru_headers(self) -> None:
        container = FakeCosmosContainer()
        store = AzureCosmosStore(container)
        store.load_dataset(make_mini_dataset(), BASE_TIME)

        ctx = store.get_incident_context("inc-breach")
        active, active_metrics = store.list_active_incidents()

        # Incident (1) + Service (1) + SLA (1) + 1 Customer (1) + Actions query (2.5)
        assert not isinstance(
            container.client_connection.last_response_headers, dict
        )
        assert ctx.metrics.ru_charge == pytest.approx(6.5)
        assert active_metrics.ru_charge > ctx.metrics.ru_charge
        assert len(active) == 2

    def test_sums_ru_charges_across_multiple_query_pages_via_response_hook(
        self,
    ) -> None:
        paged_container = FakeCosmosContainer(page_size=2)
        unpaged_container = FakeCosmosContainer(page_size=None)
        paged_store = AzureCosmosStore(paged_container)
        unpaged_store = AzureCosmosStore(unpaged_container)
        paged_store.load_dataset(make_mini_dataset(), BASE_TIME)
        unpaged_store.load_dataset(make_mini_dataset(), BASE_TIME)

        paged_incidents, paged_metrics = paged_store.query_incidents()
        unpaged_incidents, unpaged_metrics = unpaged_store.query_incidents()

        assert paged_incidents == unpaged_incidents
        # 7 incidents with page_size=2 -> 4 pages, so RU charge is 4x single page.
        assert paged_metrics.ru_charge == pytest.approx(
            round(4 * unpaged_metrics.ru_charge, 2)
        )

    def test_malformed_ru_header_defaults_safely_to_zero(self) -> None:
        store = AzureCosmosStore(_MalformedHeaderContainer())
        store.load_dataset(make_mini_dataset(), BASE_TIME)

        ctx = store.get_incident_context("inc-breach")

        assert ctx.metrics.ru_charge == 0.0

    def test_multi_instance_log_agent_action_generates_globally_unique_ids(
        self,
    ) -> None:
        container = FakeCosmosContainer()
        store_a = AzureCosmosStore(container)
        store_b = AzureCosmosStore(container)
        store_a.load_dataset(make_mini_dataset(), BASE_TIME)

        act_a, _ = store_a.log_agent_action(
            "inc-breach", ActionType.NOTE, "Note A", "LOGGED"
        )
        act_b, _ = store_b.log_agent_action(
            "inc-approach", ActionType.NOTE, "Note B", "LOGGED"
        )

        assert act_a.action_id != act_b.action_id

    def test_412_conflict_sets_actual_etag_none_without_extra_read(self) -> None:
        container = FakeCosmosContainer()
        store = AzureCosmosStore(container)
        store.load_dataset(make_mini_dataset(), BASE_TIME)
        etag = store.get_incident_context("inc-breach").etag
        store.update_incident_status("inc-breach", IncidentStatus.MITIGATED, etag)

        with pytest.raises(ConcurrencyConflictError) as exc_info:
            store.update_incident_status(
                "inc-breach", IncidentStatus.INVESTIGATING, etag
            )

        assert exc_info.value.status_code == 412
        assert exc_info.value.actual_etag is None

    def test_replace_item_concurrent_delete_404_maps_to_entity_not_found(self) -> None:
        store = AzureCosmosStore(_ReplaceRaceContainer(error_status=404))
        store.load_dataset(make_mini_dataset(), BASE_TIME)
        etag = store.get_incident_context("inc-breach").etag

        with pytest.raises(EntityNotFoundError, match="inc-breach"):
            store.update_incident_status("inc-breach", IncidentStatus.MITIGATED, etag)

    def test_replace_item_unexpected_http_500_propagates(self) -> None:
        store = AzureCosmosStore(_ReplaceRaceContainer(error_status=500))
        store.load_dataset(make_mini_dataset(), BASE_TIME)
        etag = store.get_incident_context("inc-breach").etag

        with pytest.raises(FakeCosmosHttpError, match="500"):
            store.update_incident_status("inc-breach", IncidentStatus.MITIGATED, etag)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"endpoint": "", "key": "k"},
            {"endpoint": "http://localhost:8081", "key": "  "},
            {"endpoint": "http://localhost:8081", "key": "k", "database_name": ""},
            {"endpoint": "http://localhost:8081", "key": "k", "container_name": " "},
        ],
    )
    def test_from_connection_rejects_blank_connection_params(
        self, kwargs: dict[str, Any]
    ) -> None:
        with pytest.raises(ValueError, match="non-empty"):
            AzureCosmosStore.from_connection(**kwargs)

    def test_from_connection_raises_clear_error_when_sdk_missing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setitem(sys.modules, "azure", None)
        monkeypatch.setitem(sys.modules, "azure.core", None)
        monkeypatch.setitem(sys.modules, "azure.cosmos", None)

        with pytest.raises(RuntimeError, match="azure-cosmos"):
            AzureCosmosStore.from_connection("http://localhost:8081", "test-key")

    def test_from_connection_wires_client_partition_key_and_match_condition(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        recorded: dict[str, Any] = {}
        fake_container = FakeCosmosContainer()
        sentinel_match = object()

        class _FakeDatabase:
            def create_container_if_not_exists(
                self, *, id: str, partition_key: Any
            ) -> FakeCosmosContainer:
                recorded["container_id"] = id
                recorded["partition_key_path"] = partition_key["path"]
                return fake_container

        class _FakeClient:
            def __init__(
                self, endpoint: str, *, credential: str, connection_verify: bool
            ) -> None:
                recorded["endpoint"] = endpoint
                recorded["credential"] = credential
                recorded["connection_verify"] = connection_verify

            def create_database_if_not_exists(self, *, id: str) -> _FakeDatabase:
                recorded["database_id"] = id
                return _FakeDatabase()

        fake_core = types.ModuleType("azure.core")
        fake_core.MatchConditions = types.SimpleNamespace(  # type: ignore[attr-defined]
            IfNotModified=sentinel_match
        )
        def _make_partition_key(*, path: str) -> dict[str, str]:
            return {"path": path}

        fake_cosmos = types.ModuleType("azure.cosmos")
        fake_cosmos.CosmosClient = _FakeClient  # type: ignore[attr-defined]
        fake_cosmos.PartitionKey = _make_partition_key  # type: ignore[attr-defined]

        monkeypatch.setitem(sys.modules, "azure", types.ModuleType("azure"))
        monkeypatch.setitem(sys.modules, "azure.core", fake_core)
        monkeypatch.setitem(sys.modules, "azure.cosmos", fake_cosmos)

        store = AzureCosmosStore.from_connection(
            "http://localhost:8081",
            "local-key",
            database_name="test_db",
            container_name="test_container",
            connection_verify=False,
        )
        store.load_dataset(make_mini_dataset(), BASE_TIME)
        etag = store.get_incident_context("inc-breach").etag
        store.update_incident_status("inc-breach", IncidentStatus.MITIGATED, etag)

        assert recorded == {
            "endpoint": "http://localhost:8081",
            "credential": "local-key",
            "connection_verify": False,
            "database_id": "test_db",
            "container_id": "test_container",
            "partition_key_path": "/pk",
        }
        assert fake_container.last_match_condition is sentinel_match

    def test_evaluate_operational_passes_all_8_scenarios_on_azure_cosmos_store(
        self,
    ) -> None:
        dataset = generate_dataset()
        cfg = GroundTruthConfig(reference_time=DEFAULT_REFERENCE_TIME)
        gt = compute_ground_truth(dataset, cfg)
        store = AzureCosmosStore(FakeCosmosContainer())
        store.load_dataset(dataset, DEFAULT_REFERENCE_TIME)

        results = evaluate_operational(store, gt, cfg)

        assert all(r.status is ScenarioStatus.PASS for r in results[:8])
        assert all(r.status is ScenarioStatus.UNSUPPORTED for r in results[8:])
