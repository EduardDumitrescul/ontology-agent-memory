"""LocalCosmosStore-specific unit tests (embedder injection and atomic reload)."""

from __future__ import annotations

from typing import Any

import pytest
from helpers import BASE_TIME, make_mini_dataset

from agent_memory.operational.store import LocalCosmosStore


class _ToggleEmbedder:
    """Fake embedder whose output mode and dimensions can be controlled."""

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


class TestLocalCosmosStore:
    @pytest.mark.parametrize("bad_dims", [0, -4, True, False, 1.5])
    def test_init_rejects_invalid_embedder_dimensions(self, bad_dims: Any) -> None:
        with pytest.raises(ValueError, match="embedder.dimensions"):
            LocalCosmosStore(embedder=_ToggleEmbedder(dims=bad_dims))

    @pytest.mark.parametrize(
        ("failure_mode", "match"),
        [("wrong_dims", "dims"), ("nan", "non-finite")],
    )
    def test_failed_reload_preserves_previous_snapshot_atomically(
        self, failure_mode: str, match: str
    ) -> None:
        embedder = _ToggleEmbedder(mode="valid")
        store = LocalCosmosStore(embedder=embedder)
        store.load_dataset(make_mini_dataset(), BASE_TIME)
        prior_etag = store.get_incident_context("inc-breach").etag

        embedder.mode = failure_mode
        with pytest.raises(ValueError, match=match):
            store.load_dataset(make_mini_dataset(), BASE_TIME)

        assert len(store.list_services()[0]) == 4
        assert store.get_incident_context("inc-breach").etag == prior_etag

    @pytest.mark.parametrize(
        ("failure_mode", "match"),
        [("wrong_dims", "dims"), ("nan", "non-finite")],
    )
    def test_find_runbooks_rejects_corrupt_query_embedding(
        self, failure_mode: str, match: str
    ) -> None:
        embedder = _ToggleEmbedder(mode="valid")
        store = LocalCosmosStore(embedder=embedder)
        store.load_dataset(make_mini_dataset(), BASE_TIME)

        embedder.mode = failure_mode
        with pytest.raises(ValueError, match=match):
            store.find_runbooks("svc-core", "503")

    def test_default_hash_embedder_scores_blank_query_as_zero(self) -> None:
        store = LocalCosmosStore()
        store.load_dataset(make_mini_dataset(), BASE_TIME)

        result = store.find_runbooks("svc-core", "   ", top_k=1)

        assert len(result.matches) == 1
        assert result.matches[0].score == 0.0
