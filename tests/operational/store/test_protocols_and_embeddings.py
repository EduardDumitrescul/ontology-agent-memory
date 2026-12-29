"""Unit tests for operational store protocols, DTOs, and embedding helpers."""

from __future__ import annotations

import math
from dataclasses import FrozenInstanceError
from typing import Any

import pytest
from helpers import make_mini_dataset

from agent_memory.data.ground_truth import CONFLICT_HTTP_STATUS, SlaResponseState
from agent_memory.operational.store import (
    DEFAULT_EMBEDDING_DIM,
    ConcurrencyConflictError,
    DependencyTraversal,
    DeterministicHashEmbedder,
    EntityNotFoundError,
    IncidentContext,
    IncidentRecord,
    OperationMetrics,
    RunbookMatch,
    RunbookSearchResult,
    cosine_similarity,
    hybrid_similarity_score,
    lexical_overlap_score,
)
from agent_memory.operational.store.validation import embed_checked


def make_metrics(
    *,
    latency_ms: float = 1.2,
    ru_charge: float = 2.5,
    cross_partition: bool = False,
) -> OperationMetrics:
    return OperationMetrics(
        latency_ms=latency_ms,
        ru_charge=ru_charge,
        cross_partition=cross_partition,
    )


def make_incident_context(
    *,
    etag: str = '"v1"',
    elapsed_min: float = 12.0,
    sla_response_state: SlaResponseState = SlaResponseState.BREACHED,
) -> IncidentContext:
    ds = make_mini_dataset()
    return IncidentContext(
        incident=ds.incidents[0],
        etag=etag,
        service=ds.services[0],
        sla=ds.slas[0],
        elapsed_min=elapsed_min,
        sla_response_state=sla_response_state,
        impacted_customers=(ds.customers[0],),
        recent_actions=(ds.agent_actions[0],),
        metrics=make_metrics(),
    )


class TestStoreExceptions:
    def test_entity_not_found_exposes_attributes_and_message(self) -> None:
        err = EntityNotFoundError("Incident", "inc-999")

        assert isinstance(err, LookupError)
        assert err.entity_type == "Incident"
        assert err.entity_id == "inc-999"
        assert "Incident not found: inc-999" in str(err)

    @pytest.mark.parametrize(
        ("entity_type", "entity_id"),
        [
            ("", "inc-1"),
            ("   ", "inc-1"),
            ("Incident", ""),
            ("Incident", "   "),
            (123, "inc-1"),
            ("Incident", None),
        ],
    )
    def test_entity_not_found_rejects_blank_fields(
        self, entity_type: Any, entity_id: Any
    ) -> None:
        with pytest.raises(ValueError, match="non-empty"):
            EntityNotFoundError(entity_type, entity_id)

    def test_concurrency_conflict_defaults_to_http_412(self) -> None:
        err = ConcurrencyConflictError("inc-002", '"v1"', '"v2"')

        assert err.incident_id == "inc-002"
        assert err.expected_etag == '"v1"'
        assert err.actual_etag == '"v2"'
        assert err.status_code == CONFLICT_HTTP_STATUS
        assert "412" in str(err)
        assert "inc-002" in str(err)

    def test_concurrency_conflict_allows_omitting_actual_etag(self) -> None:
        err = ConcurrencyConflictError("inc-002", '"v1"')

        assert err.actual_etag is None
        assert err.status_code == CONFLICT_HTTP_STATUS
        assert "inc-002" in str(err)

    @pytest.mark.parametrize(
        ("incident_id", "expected_etag", "actual_etag"),
        [
            ("", '"v1"', '"v2"'),
            ("inc-1", "  ", '"v2"'),
            ("inc-1", '"v1"', ""),
            ("inc-1", '"v1"', "   "),
        ],
    )
    def test_concurrency_conflict_rejects_blank_fields(
        self, incident_id: str, expected_etag: str, actual_etag: str
    ) -> None:
        with pytest.raises(ValueError, match="non-empty"):
            ConcurrencyConflictError(incident_id, expected_etag, actual_etag)


class TestStoreDTOs:
    def test_operation_metrics_accepts_zero_bounds(self) -> None:
        metrics = OperationMetrics(latency_ms=0.0, ru_charge=0.0)

        assert metrics.latency_ms == 0.0
        assert metrics.ru_charge == 0.0
        assert metrics.cross_partition is False

    def test_operation_metrics_is_immutable(self) -> None:
        metrics = make_metrics()

        with pytest.raises(FrozenInstanceError):
            metrics.ru_charge = 5.0  # type: ignore[misc]

    @pytest.mark.parametrize(
        ("latency_ms", "ru_charge", "match"),
        [
            (-0.1, 1.0, "latency_ms"),
            (float("nan"), 1.0, "latency_ms"),
            (float("inf"), 1.0, "latency_ms"),
            (True, 1.0, "latency_ms"),
            (1.0, -0.5, "ru_charge"),
            (1.0, float("nan"), "ru_charge"),
            (1.0, float("-inf"), "ru_charge"),
            (1.0, False, "ru_charge"),
        ],
    )
    def test_operation_metrics_rejects_negative_or_non_finite_values(
        self, latency_ms: Any, ru_charge: Any, match: str
    ) -> None:
        with pytest.raises(ValueError, match=match):
            OperationMetrics(latency_ms=latency_ms, ru_charge=ru_charge)

    def test_incident_record_stores_incident_and_etag(self) -> None:
        ds = make_mini_dataset()
        record = IncidentRecord(incident=ds.incidents[0], etag='"v1"')

        assert record.incident == ds.incidents[0]
        assert record.etag == '"v1"'

    @pytest.mark.parametrize("bad_etag", ["", "   "])
    def test_incident_record_rejects_blank_etag(self, bad_etag: str) -> None:
        ds = make_mini_dataset()
        with pytest.raises(ValueError, match="etag"):
            IncidentRecord(incident=ds.incidents[0], etag=bad_etag)

    def test_incident_context_accepts_zero_elapsed_minutes(self) -> None:
        ctx = make_incident_context(
            etag='"v1"',
            elapsed_min=0.0,
            sla_response_state=SlaResponseState.WITHIN_TARGET,
        )

        assert ctx.etag == '"v1"'
        assert ctx.elapsed_min == 0.0

    @pytest.mark.parametrize(
        ("etag", "elapsed_min", "match"),
        [
            ("", 5.0, "etag"),
            ("   ", 5.0, "etag"),
            ('"v1"', -1.0, "elapsed_min"),
            ('"v1"', float("nan"), "elapsed_min"),
            ('"v1"', float("inf"), "elapsed_min"),
        ],
    )
    def test_incident_context_rejects_invalid_etag_or_elapsed_min(
        self, etag: str, elapsed_min: float, match: str
    ) -> None:
        with pytest.raises(ValueError, match=match):
            make_incident_context(etag=etag, elapsed_min=elapsed_min)

    def test_dependency_traversal_stores_graph_payload(self) -> None:
        ds = make_mini_dataset()
        traversal = DependencyTraversal(
            root_service_id="svc-core",
            upstream_service_ids=(),
            downstream_service_ids=("svc-mid", "svc-edge"),
            impacted_customers=(ds.customers[0],),
            linked_incidents=(ds.incidents[1],),
            metrics=make_metrics(),
        )

        assert traversal.root_service_id == "svc-core"
        assert traversal.downstream_service_ids == ("svc-mid", "svc-edge")

    @pytest.mark.parametrize("bad_id", ["", "   "])
    def test_dependency_traversal_rejects_blank_root_service_id(
        self, bad_id: str
    ) -> None:
        with pytest.raises(ValueError, match="root_service_id"):
            DependencyTraversal(
                root_service_id=bad_id,
                upstream_service_ids=(),
                downstream_service_ids=(),
                impacted_customers=(),
                linked_incidents=(),
                metrics=make_metrics(),
            )

    def test_runbook_match_accepts_unit_interval_bounds(self) -> None:
        ds = make_mini_dataset()
        match = RunbookMatch(
            runbook=ds.runbooks[0], score=1.0, vector_score=0.0, lexical_score=1.0
        )

        assert match.score == 1.0
        assert match.vector_score == 0.0

    @pytest.mark.parametrize(
        ("score", "vector_score", "lexical_score", "match"),
        [
            (-0.01, 0.5, 0.5, "score"),
            (1.01, 0.5, 0.5, "score"),
            (float("nan"), 0.5, 0.5, "score"),
            (True, 0.5, 0.5, "score"),
            (0.5, float("inf"), 0.5, "vector_score"),
            (0.5, False, 0.5, "vector_score"),
            (0.5, 0.5, -0.1, "lexical_score"),
            (0.5, 0.5, float("nan"), "lexical_score"),
        ],
    )
    def test_runbook_match_rejects_out_of_range_or_non_finite_scores(
        self,
        score: Any,
        vector_score: Any,
        lexical_score: Any,
        match: str,
    ) -> None:
        ds = make_mini_dataset()
        with pytest.raises(ValueError, match=match):
            RunbookMatch(
                runbook=ds.runbooks[0],
                score=score,
                vector_score=vector_score,
                lexical_score=lexical_score,
            )

    def test_runbook_search_result_stores_matches(self) -> None:
        ds = make_mini_dataset()
        match = RunbookMatch(
            runbook=ds.runbooks[0], score=0.9, vector_score=0.85, lexical_score=1.0
        )
        result = RunbookSearchResult(
            service_id="svc-core",
            query="503",
            matches=(match,),
            metrics=make_metrics(),
        )

        assert result.matches == (match,)

    @pytest.mark.parametrize("bad_id", ["", "   "])
    def test_runbook_search_result_rejects_blank_service_id(
        self, bad_id: str
    ) -> None:
        with pytest.raises(ValueError, match="service_id"):
            RunbookSearchResult(
                service_id=bad_id, query="503", matches=(), metrics=make_metrics()
            )


class TestDeterministicHashEmbedder:
    @pytest.mark.parametrize("bad_dim", [0, -1, -64, True, False, 1.5])
    def test_rejects_invalid_dimensions(self, bad_dim: Any) -> None:
        with pytest.raises(ValueError, match="dimensions"):
            DeterministicHashEmbedder(dimensions=bad_dim)

    def test_produces_deterministic_unit_norm_vectors(self) -> None:
        embedder_a = DeterministicHashEmbedder()
        embedder_b = DeterministicHashEmbedder(dimensions=DEFAULT_EMBEDDING_DIM)

        vec_a = embedder_a.embed("503 errors on login and JWT validation timeouts")
        vec_b = embedder_b.embed("503 ERRORS on Login, and JWT validation timeouts!")

        assert embedder_a.dimensions == DEFAULT_EMBEDDING_DIM
        assert len(vec_a) == DEFAULT_EMBEDDING_DIM
        assert vec_a == vec_b
        assert math.isclose(math.hypot(*vec_a), 1.0, rel_tol=1e-9)

    @pytest.mark.parametrize(("dimensions", "text"), [(1, "503"), (32, "jwt")])
    def test_supports_single_token_and_custom_dimensions(
        self, dimensions: int, text: str
    ) -> None:
        embedder = DeterministicHashEmbedder(dimensions=dimensions)

        vec = embedder.embed(text)

        assert len(vec) == dimensions
        assert math.isclose(math.hypot(*vec), 1.0, rel_tol=1e-9)

    @pytest.mark.parametrize("blank_text", ["", "   ", "--- !!! ???"])
    def test_returns_zero_vector_for_text_without_tokens(
        self, blank_text: str
    ) -> None:
        embedder = DeterministicHashEmbedder(dimensions=16)

        assert embedder.embed(blank_text) == (0.0,) * 16

    @pytest.mark.parametrize("bad_text", [None, 503, ["503"]])
    def test_embed_rejects_non_string_input(self, bad_text: Any) -> None:
        embedder = DeterministicHashEmbedder(dimensions=16)

        with pytest.raises(ValueError, match="string"):
            embedder.embed(bad_text)

    def test_embed_checked_returns_immutable_float_tuple_for_list_embedder(
        self,
    ) -> None:
        class _ListEmbedder:
            dimensions = 2

            def embed(self, text: str) -> Any:
                _ = text
                return [1, 0.5]

        vec = embed_checked(_ListEmbedder(), 2, "503")

        assert isinstance(vec, tuple)
        assert vec == (1.0, 0.5)

    @pytest.mark.parametrize("bad_vec", [[True, 0.5], ["1.0", 0.5]])
    def test_embed_checked_rejects_bool_or_non_numeric_elements(
        self, bad_vec: list[Any]
    ) -> None:
        class _InvalidEmbedder:
            dimensions = 2

            def embed(self, text: str) -> Any:
                _ = text
                return bad_vec

        with pytest.raises(ValueError, match="non-finite"):
            embed_checked(_InvalidEmbedder(), 2, "503")

    def test_ranks_matching_symptom_runbook_above_unrelated_runbook(self) -> None:
        embedder = DeterministicHashEmbedder()
        query_vec = embedder.embed("503 login failure JWT timeout Redis memory")
        relevant_vec = embedder.embed(
            "Token cache exhaustion: 503 errors on login and JWT validation timeouts; "
            "Redis memory > 95%"
        )
        unrelated_vec = embedder.embed(
            "TLS certificate expiry: Handshake failures and 502 Bad Gateway responses"
        )

        assert cosine_similarity(query_vec, relevant_vec) > cosine_similarity(
            query_vec, unrelated_vec
        )


class TestSimilarityScoring:
    @pytest.mark.parametrize(
        ("vec_a", "vec_b", "expected"),
        [
            ((1.0, 0.0), (1.0, 0.0), 1.0),
            ((1.0, 0.0), (0.0, 1.0), 0.0),
            ((1.0, 0.0), (-1.0, 0.0), -1.0),
            ((0.0, 0.0), (1.0, 0.0), 0.0),
            ((1.0, 0.0), (0.0, 0.0), 0.0),
            ((3.0, 4.0), (6.0, 8.0), 1.0),
            ((1e200, 0.0), (1e200, 0.0), 1.0),
            ((1.5e308, 1.5e308), (1.5e308, 1.5e308), 1.0),
        ],
    )
    def test_cosine_similarity_handles_standard_zero_and_large_vectors(
        self,
        vec_a: tuple[float, ...],
        vec_b: tuple[float, ...],
        expected: float,
    ) -> None:
        assert math.isclose(cosine_similarity(vec_a, vec_b), expected, abs_tol=1e-9)

    @pytest.mark.parametrize(
        ("vec_a", "vec_b", "match"),
        [
            ((), (), "non-empty"),
            ((1.0,), (), "non-empty"),
            ((), (1.0,), "non-empty"),
            ((1.0, 2.0), (1.0,), "match"),
            ((float("nan"), 0.0), (1.0, 0.0), "finite"),
            ((1.0, 0.0), (float("inf"), 0.0), "finite"),
            ((float("-inf"), 0.0), (1.0, 0.0), "finite"),
        ],
    )
    def test_cosine_similarity_rejects_empty_mismatched_or_non_finite_vectors(
        self, vec_a: tuple[float, ...], vec_b: tuple[float, ...], match: str
    ) -> None:
        with pytest.raises(ValueError, match=match):
            cosine_similarity(vec_a, vec_b)

    @pytest.mark.parametrize(
        ("query", "document", "expected"),
        [
            ("503 jwt redis", "HTTP 503 error on JWT check in Redis", 1.0),
            ("503 jwt redis unknown", "HTTP 503 error on Redis", 0.5),
            ("503 503 redis", "Redis timeout", 0.5),
            ("429 quota", "TLS certificate expiry", 0.0),
            ("", "HTTP 503 error", 0.0),
            ("!!!", "HTTP 503 error", 0.0),
            ("503", "", 0.0),
        ],
    )
    def test_lexical_overlap_score_computes_unique_token_recall(
        self, query: str, document: str, expected: float
    ) -> None:
        assert math.isclose(
            lexical_overlap_score(query, document), expected, abs_tol=1e-9
        )

    @pytest.mark.parametrize(("query", "document"), [(None, "doc"), ("q", 123)])
    def test_lexical_overlap_score_rejects_non_string_inputs(
        self, query: Any, document: Any
    ) -> None:
        with pytest.raises(ValueError, match="strings"):
            lexical_overlap_score(query, document)

    def test_hybrid_score_uses_default_weights_and_clamps_negative_cosine(
        self,
    ) -> None:
        combined, vector_score, lexical_score = hybrid_similarity_score(
            query="503 redis",
            document="503 error in redis",
            query_vector=(1.0, 0.0),
            document_vector=(-1.0, 0.0),
        )

        assert vector_score == 0.0
        assert lexical_score == 1.0
        assert math.isclose(combined, 0.3, abs_tol=1e-9)

    @pytest.mark.parametrize(
        ("vector_weight", "lexical_weight", "expected_combined"),
        [
            (1.0, 0.0, 1.0),
            (0.0, 1.0, 0.5),
            (3.0, 1.0, 0.875),
            (1e308, 1e308, 0.75),
        ],
    )
    def test_hybrid_score_normalizes_custom_and_single_signal_weights(
        self,
        vector_weight: float,
        lexical_weight: float,
        expected_combined: float,
    ) -> None:
        combined, vector_score, lexical_score = hybrid_similarity_score(
            query="503 missing",
            document="503 error",
            query_vector=(1.0, 0.0),
            document_vector=(1.0, 0.0),
            vector_weight=vector_weight,
            lexical_weight=lexical_weight,
        )

        assert math.isclose(vector_score, 1.0, abs_tol=1e-9)
        assert math.isclose(lexical_score, 0.5, abs_tol=1e-9)
        assert math.isclose(combined, expected_combined, abs_tol=1e-9)

    @pytest.mark.parametrize(
        ("vector_weight", "lexical_weight", "match"),
        [
            (-0.1, 1.0, "non-negative"),
            (1.0, -0.1, "non-negative"),
            (0.0, 0.0, "positive"),
            (float("nan"), 1.0, "finite"),
            (1.0, float("inf"), "finite"),
            (float("-inf"), 1.0, "finite"),
        ],
    )
    def test_hybrid_score_rejects_invalid_or_non_finite_weights(
        self, vector_weight: float, lexical_weight: float, match: str
    ) -> None:
        with pytest.raises(ValueError, match=match):
            hybrid_similarity_score(
                query="503",
                document="503",
                query_vector=(1.0,),
                document_vector=(1.0,),
                vector_weight=vector_weight,
                lexical_weight=lexical_weight,
            )
