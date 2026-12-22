"""AzureCosmosStore-specific unit tests (RU headers, SDK boundary, eval parity)."""

from __future__ import annotations

import sys
import types
from collections.abc import Callable, Iterable, Mapping
from typing import Any

import pytest
from helpers import BASE_TIME, make_mini_dataset
from operational.store.fake_cosmos import (
    FAKE_MATCH_CONDITION,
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


def _make_store(
    container: FakeCosmosContainer | None = None, **kwargs: Any
) -> AzureCosmosStore:
    return AzureCosmosStore(
        container if container is not None else FakeCosmosContainer(),
        match_condition=FAKE_MATCH_CONDITION,
        **kwargs,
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


class _FailMidUpsertContainer(FakeCosmosContainer):
    """Fake container that fails on the Nth upsert after `arm()` is called."""

    def __init__(self) -> None:
        super().__init__()
        self._fail_after: int | None = None
        self._count = 0

    def arm_failure_after(self, upserts: int) -> None:
        self._fail_after = upserts
        self._count = 0

    def upsert_item(self, body: dict[str, Any]) -> dict[str, Any]:
        if self._fail_after is not None:
            self._count += 1
            if self._count > self._fail_after:
                raise FakeCosmosHttpError(503, "Simulated mid-reload outage")
        return super().upsert_item(body)


class _NoHookQueryContainer(FakeCosmosContainer):
    """Fake container whose query_items ignores `response_hook`."""

    def query_items(
        self,
        query: str,
        parameters: list[dict[str, Any]] | None = None,
        partition_key: str | None = None,
        enable_cross_partition_query: bool | None = None,
        response_hook: Callable[[Mapping[str, Any], Any], None] | None = None,
    ) -> Iterable[dict[str, Any]]:
        _ = response_hook
        prev_headers = self.client_connection.last_response_headers
        items = list(
            super().query_items(
                query,
                parameters=parameters,
                partition_key=partition_key,
                enable_cross_partition_query=enable_cross_partition_query,
                response_hook=None,
            )
        )
        # Keep stale previous headers untouched to verify no stale RU leakage.
        self.client_connection.last_response_headers = prev_headers
        return items


class TestAzureCosmosStore:
    @pytest.mark.parametrize("bad_dims", [0, -4, True, False, 1.5])
    def test_init_rejects_invalid_embedder_dimensions(self, bad_dims: Any) -> None:
        with pytest.raises(ValueError, match="embedder.dimensions"):
            _make_store(embedder=_BadEmbedder(dims=bad_dims))

    def test_failed_reload_preserves_existing_container_documents(self) -> None:
        container = FakeCosmosContainer()
        embedder = _BadEmbedder(mode="valid")
        store = _make_store(container, embedder=embedder)
        store.load_dataset(make_mini_dataset(), BASE_TIME)
        prior_etag = store.get_incident_context("inc-breach").etag

        embedder.mode = "nan"
        with pytest.raises(ValueError, match="non-finite"):
            store.load_dataset(make_mini_dataset(), BASE_TIME)

        assert store.get_incident_context("inc-breach").etag == prior_etag

    def test_mid_upsert_failure_does_not_delete_previously_loaded_documents(
        self,
    ) -> None:
        container = _FailMidUpsertContainer()
        store = _make_store(container)
        store.load_dataset(make_mini_dataset(), BASE_TIME)

        # Fail mid-way through upserting a reload: stale deletions must not run.
        container.arm_failure_after(2)
        with pytest.raises(FakeCosmosHttpError, match="mid-reload outage"):
            store.load_dataset(make_mini_dataset(), BASE_TIME)

        assert len(store.list_services()[0]) == 4
        assert store.get_incident_context("inc-breach").service.service_id == "svc-core"

    def test_query_without_response_hook_returns_zero_ru_instead_of_stale_header(
        self,
    ) -> None:
        container = _NoHookQueryContainer()
        store = _make_store(container)
        store.load_dataset(make_mini_dataset(), BASE_TIME)
        # Seed a large stale RU value in last_response_headers from a prior call.
        container.client_connection.last_response_headers = CaseInsensitiveMapping(
            {"X-MS-Request-Charge": "999.99"}
        )

        services, metrics = store.list_services()

        assert len(services) == 4
        assert metrics.ru_charge == 0.0

    @pytest.mark.parametrize(
        ("failure_mode", "match"),
        [("wrong_dims", "dims"), ("nan", "non-finite")],
    )
    def test_find_runbooks_rejects_corrupt_query_embedding(
        self, failure_mode: str, match: str
    ) -> None:
        embedder = _BadEmbedder(mode="valid")
        store = _make_store(embedder=embedder)
        store.load_dataset(make_mini_dataset(), BASE_TIME)

        embedder.mode = failure_mode
        with pytest.raises(ValueError, match=match):
            store.find_runbooks("svc-core", "503")

    def test_fresh_store_instance_reads_persisted_reference_time_and_counts_ru(
        self,
    ) -> None:
        container = FakeCosmosContainer()
        writer = _make_store(container)
        writer.load_dataset(make_mini_dataset(), BASE_TIME)

        reader = _make_store(container)
        ctx = reader.get_incident_context("inc-breach")

        assert ctx.elapsed_min == pytest.approx(12.0)
        # Incident(1) + Meta(1) + Service(1) + SLA(1) + Customer(1) + Actions(2.5)
        assert ctx.metrics.ru_charge == pytest.approx(7.5)

    def test_uninitialized_container_raises_runtime_error_without_reference_time(
        self,
    ) -> None:
        container = FakeCosmosContainer()
        writer = _make_store(container)
        writer.load_dataset(make_mini_dataset(), BASE_TIME)
        container.delete_item("Meta:reference_time", "catalog")

        reader = _make_store(container)
        with pytest.raises(RuntimeError, match="reference_time"):
            reader.get_incident_context("inc-breach")

    def test_accumulates_case_insensitive_mapping_ru_headers(self) -> None:
        container = FakeCosmosContainer()
        store = _make_store(container)
        store.load_dataset(make_mini_dataset(), BASE_TIME)

        ctx = store.get_incident_context("inc-breach")
        active, active_metrics = store.list_active_incidents()

        assert not isinstance(
            container.client_connection.last_response_headers, dict
        )
        assert ctx.metrics.ru_charge == pytest.approx(6.5)
        assert active_metrics.ru_charge > ctx.metrics.ru_charge
        assert len(active) == 2

    def test_sums_ru_charges_across_multiple_query_pages_via_response_hook(
        self,
    ) -> None:
        paged_store = _make_store(FakeCosmosContainer(page_size=2))
        unpaged_store = _make_store(FakeCosmosContainer(page_size=None))
        paged_store.load_dataset(make_mini_dataset(), BASE_TIME)
        unpaged_store.load_dataset(make_mini_dataset(), BASE_TIME)

        paged_incidents, paged_metrics = paged_store.query_incidents()
        unpaged_incidents, unpaged_metrics = unpaged_store.query_incidents()

        assert paged_incidents == unpaged_incidents
        assert paged_metrics.ru_charge == pytest.approx(
            round(4 * unpaged_metrics.ru_charge, 2)
        )

    def test_malformed_ru_header_defaults_safely_to_zero(self) -> None:
        store = _make_store(_MalformedHeaderContainer())
        store.load_dataset(make_mini_dataset(), BASE_TIME)

        ctx = store.get_incident_context("inc-breach")

        assert ctx.metrics.ru_charge == 0.0

    def test_multi_instance_log_agent_action_generates_globally_unique_ids(
        self,
    ) -> None:
        container = FakeCosmosContainer()
        store_a = _make_store(container)
        store_b = _make_store(container)
        store_a.load_dataset(make_mini_dataset(), BASE_TIME)

        act_a, _ = store_a.log_agent_action(
            "inc-breach", ActionType.NOTE, "Note A", "LOGGED"
        )
        act_b, _ = store_b.log_agent_action(
            "inc-approach", ActionType.NOTE, "Note B", "LOGGED"
        )

        assert act_a.action_id != act_b.action_id

    def test_412_conflict_sets_actual_etag_none_without_extra_read(self) -> None:
        store = _make_store()
        store.load_dataset(make_mini_dataset(), BASE_TIME)
        etag = store.get_incident_context("inc-breach").etag
        store.update_incident_status("inc-breach", IncidentStatus.MITIGATED, etag)

        with pytest.raises(ConcurrencyConflictError) as exc_info:
            store.update_incident_status(
                "inc-breach", IncidentStatus.INVESTIGATING, etag
            )

        assert exc_info.value.status_code == 412
        assert exc_info.value.actual_etag is None

    def test_update_without_match_condition_or_azure_core_raises_clear_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setitem(sys.modules, "azure", None)
        monkeypatch.setitem(sys.modules, "azure.core", None)
        store = AzureCosmosStore(FakeCosmosContainer())
        store.load_dataset(make_mini_dataset(), BASE_TIME)
        etag = store.get_incident_context("inc-breach").etag

        with pytest.raises(RuntimeError, match="azure-core"):
            store.update_incident_status("inc-breach", IncidentStatus.MITIGATED, etag)

    def test_replace_item_concurrent_delete_404_maps_to_entity_not_found(self) -> None:
        store = _make_store(_ReplaceRaceContainer(error_status=404))
        store.load_dataset(make_mini_dataset(), BASE_TIME)
        etag = store.get_incident_context("inc-breach").etag

        with pytest.raises(EntityNotFoundError, match="inc-breach"):
            store.update_incident_status("inc-breach", IncidentStatus.MITIGATED, etag)

    def test_replace_item_unexpected_http_500_propagates(self) -> None:
        store = _make_store(_ReplaceRaceContainer(error_status=500))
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
        store = _make_store()
        store.load_dataset(dataset, DEFAULT_REFERENCE_TIME)

        results = evaluate_operational(store, gt, cfg)

        assert all(r.status is ScenarioStatus.PASS for r in results[:8])
        assert all(r.status is ScenarioStatus.UNSUPPORTED for r in results[8:])
