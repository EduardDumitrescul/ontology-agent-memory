"""Reusable contract tests for any OntologyStore backend (Local & Azure)."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import pytest
from helpers import BASE_TIME, make_empty_dataset, make_mini_dataset
from operational.store.fake_cosmos import (
    FAKE_MATCH_CONDITION,
    FakeCosmosContainer,
)

from agent_memory.data.generator import DEFAULT_REFERENCE_TIME, generate_dataset
from agent_memory.data.ground_truth import (
    CONFLICT_HTTP_STATUS,
    GroundTruthConfig,
    SlaResponseState,
    compute_ground_truth,
)
from agent_memory.data.models import (
    ActionType,
    AgentAction,
    Customer,
    CustomerTier,
    Incident,
    IncidentSeverity,
    IncidentStatus,
    OntologyDataset,
    Runbook,
    Service,
    ServiceCriticality,
    ServiceDependency,
    Subscription,
)
from agent_memory.operational.store import (
    DEFAULT_AGENT_ID,
    AzureCosmosStore,
    ConcurrencyConflictError,
    EntityNotFoundError,
    LocalCosmosStore,
    OntologyStore,
)


def _dataset_with_duplicate_customer() -> OntologyDataset:
    base = make_mini_dataset()
    return make_mini_dataset(customers=(*base.customers, base.customers[0]))


def _dataset_with_unknown_sla() -> OntologyDataset:
    base = make_mini_dataset()
    bad_svc = Service(
        "svc-bad", "Bad", ServiceCriticality.TIER_2, "team-x", "sla-missing"
    )
    return make_mini_dataset(services=(*base.services, bad_svc))


def _dataset_with_unknown_subscription_customer() -> OntologyDataset:
    base = make_mini_dataset()
    return make_mini_dataset(
        subscriptions=(*base.subscriptions, Subscription("c-missing", "svc-core"))
    )


def _dataset_with_unknown_dependency() -> OntologyDataset:
    base = make_mini_dataset()
    return make_mini_dataset(
        service_dependencies=(
            *base.service_dependencies,
            ServiceDependency("svc-core", "svc-missing"),
        )
    )


def _dataset_with_orphan_runbook() -> OntologyDataset:
    base = make_mini_dataset()
    orphan = Runbook("rb-orphan", "svc-missing", "Title", "Sym", "1. Fix", "1.0")
    return make_mini_dataset(runbooks=(*base.runbooks, orphan))


def _dataset_with_unknown_incident_runbook() -> OntologyDataset:
    base = make_mini_dataset()
    bad_inc = Incident(
        "inc-bad-rb",
        "svc-core",
        IncidentSeverity.P2,
        IncidentStatus.OPEN,
        BASE_TIME - timedelta(minutes=5),
        None,
        "Mode A",
        "rb-missing",
    )
    return make_mini_dataset(incidents=(*base.incidents, bad_inc))


def _dataset_with_orphan_action() -> OntologyDataset:
    base = make_mini_dataset()
    orphan = AgentAction(
        "a-orphan",
        "inc-missing",
        "ag-1",
        ActionType.NOTE,
        "Note",
        "LOGGED",
        BASE_TIME,
    )
    return make_mini_dataset(agent_actions=(*base.agent_actions, orphan))


def _dataset_with_naive_incident_time() -> OntologyDataset:
    base = make_mini_dataset()
    naive_inc = Incident(
        "inc-naive",
        "svc-core",
        IncidentSeverity.P2,
        IncidentStatus.OPEN,
        datetime(2026, 12, 1, 11, 0),
        None,
        "Mode A",
        None,
    )
    return make_mini_dataset(incidents=(*base.incidents, naive_inc))


def _dataset_with_naive_action_time() -> OntologyDataset:
    base = make_mini_dataset()
    naive_act = AgentAction(
        "a-naive",
        "inc-breach",
        "ag-1",
        ActionType.NOTE,
        "Note",
        "LOGGED",
        datetime(2026, 12, 1, 11, 55),
    )
    return make_mini_dataset(agent_actions=(*base.agent_actions, naive_act))


@pytest.fixture(params=["local", "azure_cosmos_fake"])
def store(request: pytest.FixtureRequest) -> OntologyStore:
    """Run every contract test against both LocalCosmosStore and AzureCosmosStore."""
    if request.param == "local":
        return LocalCosmosStore()
    return AzureCosmosStore(
        FakeCosmosContainer(), match_condition=FAKE_MATCH_CONDITION
    )


class TestDatasetLoading:
    def test_load_empty_dataset_leaves_store_queryable_and_empty(
        self, store: OntologyStore
    ) -> None:
        store.load_dataset(make_empty_dataset(), BASE_TIME)

        active, active_metrics = store.list_active_incidents()
        services, _ = store.list_services()
        incidents, _ = store.query_incidents()
        actions, _ = store.query_agent_actions()

        assert active == ()
        assert services == ()
        assert incidents == ()
        assert actions == ()
        assert active_metrics.cross_partition is True

    def test_reload_dataset_replaces_previous_state_cleanly(
        self, store: OntologyStore
    ) -> None:
        store.load_dataset(make_mini_dataset(), BASE_TIME)
        store.load_dataset(make_empty_dataset(), BASE_TIME)

        incidents, _ = store.query_incidents()
        services, _ = store.list_services()

        assert incidents == ()
        assert services == ()

    def test_load_dataset_rejects_naive_reference_time(
        self, store: OntologyStore
    ) -> None:
        with pytest.raises(ValueError, match="timezone-aware"):
            store.load_dataset(make_empty_dataset(), datetime(2026, 12, 1, 12, 0))

    @pytest.mark.parametrize(
        "factory",
        [
            _dataset_with_duplicate_customer,
            _dataset_with_unknown_sla,
            _dataset_with_unknown_subscription_customer,
            _dataset_with_unknown_dependency,
            _dataset_with_orphan_runbook,
            _dataset_with_unknown_incident_runbook,
            _dataset_with_orphan_action,
            _dataset_with_naive_incident_time,
            _dataset_with_naive_action_time,
        ],
    )
    def test_load_dataset_rejects_corrupt_or_naive_datasets(
        self, store: OntologyStore, factory: Any
    ) -> None:
        with pytest.raises(ValueError):
            store.load_dataset(factory(), BASE_TIME)


class TestIncidentContextAndActiveListing:
    def test_get_incident_context_returns_enriched_single_partition_snapshot(
        self, store: OntologyStore
    ) -> None:
        store.load_dataset(make_mini_dataset(), BASE_TIME)

        ctx = store.get_incident_context("inc-breach")

        assert ctx.incident.incident_id == "inc-breach"
        assert ctx.etag.strip()
        assert ctx.service.service_id == "svc-core"
        assert ctx.sla.sla_id == "sla-ent"
        assert ctx.elapsed_min == pytest.approx(12.0)
        assert ctx.sla_response_state is SlaResponseState.BREACHED
        assert tuple(c.customer_id for c in ctx.impacted_customers) == ("c-ent",)
        assert tuple(a.action_id for a in ctx.recent_actions) == ("a-2",)
        assert ctx.metrics.cross_partition is False
        assert ctx.metrics.ru_charge > 0.0

    def test_get_incident_context_orders_customers_and_tied_actions_deterministically(
        self, store: OntologyStore
    ) -> None:
        base = make_mini_dataset()
        same_ts = BASE_TIME - timedelta(minutes=5)
        extra_customer = Customer("c-aaa", "Alpha Co", CustomerTier.ENTERPRISE, "eu")
        tied_action = AgentAction(
            "a-1b",
            "inc-breach",
            "ag-2",
            ActionType.NOTE,
            "Tie check",
            "LOGGED",
            same_ts,
        )
        store.load_dataset(
            make_mini_dataset(
                customers=(*base.customers, extra_customer),
                subscriptions=(*base.subscriptions, Subscription("c-aaa", "svc-core")),
                agent_actions=(*base.agent_actions, tied_action),
            ),
            BASE_TIME,
        )

        ctx = store.get_incident_context("inc-breach")

        assert tuple(c.customer_id for c in ctx.impacted_customers) == (
            "c-aaa",
            "c-ent",
        )
        assert tuple(a.action_id for a in ctx.recent_actions) == ("a-1b", "a-2")

    @pytest.mark.parametrize(
        ("minutes_after_open", "expected_state"),
        [
            (0.0, SlaResponseState.WITHIN_TARGET),
            (5.9, SlaResponseState.WITHIN_TARGET),
            (6.0, SlaResponseState.APPROACHING),
            (10.0, SlaResponseState.APPROACHING),
            (10.1, SlaResponseState.BREACHED),
        ],
    )
    def test_sla_response_classification_matches_exact_thresholds(
        self,
        store: OntologyStore,
        minutes_after_open: float,
        expected_state: SlaResponseState,
    ) -> None:
        ds = make_mini_dataset()
        store.load_dataset(ds, BASE_TIME)
        opened_at = ds.incidents[0].opened_at  # target_min = 10 -> 60% = 6.0m

        ctx = store.get_incident_context(
            "inc-breach",
            as_of=opened_at + timedelta(minutes=minutes_after_open),
        )

        assert ctx.sla_response_state is expected_state

    def test_list_active_incidents_orders_oldest_then_id_and_matches_etags(
        self, store: OntologyStore
    ) -> None:
        base = make_mini_dataset()
        tied_inc = Incident(
            "inc-aaa-tie",
            "svc-core",
            IncidentSeverity.P1,
            IncidentStatus.OPEN,
            base.incidents[0].opened_at,
            None,
            "Mode A",
            None,
        )
        store.load_dataset(
            make_mini_dataset(incidents=(*base.incidents, tied_inc)), BASE_TIME
        )

        records, metrics = store.list_active_incidents()

        assert tuple(r.incident.incident_id for r in records) == (
            "inc-approach",
            "inc-aaa-tie",
            "inc-breach",
        )
        assert all(
            r.etag == store.get_incident_context(r.incident.incident_id).etag
            for r in records
        )
        assert metrics.cross_partition is True

    @pytest.mark.parametrize(
        ("incident_id", "as_of", "exc_type", "match"),
        [
            ("", None, ValueError, "incident_id"),
            ("   ", None, ValueError, "incident_id"),
            ("inc-missing", None, EntityNotFoundError, "inc-missing"),
            ("inc-breach", datetime(2026, 12, 1, 12, 0), ValueError, "timezone-aware"),
            (
                "inc-breach",
                BASE_TIME - timedelta(minutes=13),
                ValueError,
                "precede",
            ),
        ],
    )
    def test_get_incident_context_rejects_invalid_inputs(
        self,
        store: OntologyStore,
        incident_id: str,
        as_of: datetime | None,
        exc_type: type[Exception],
        match: str,
    ) -> None:
        store.load_dataset(make_mini_dataset(), BASE_TIME)

        with pytest.raises(exc_type, match=match):
            store.get_incident_context(incident_id, as_of=as_of)


class TestDependencyTraversal:
    @pytest.mark.parametrize(
        ("root", "direction", "depth", "expected_up", "expected_down"),
        [
            ("svc-core", "downstream", 5, (), ("svc-edge", "svc-mid")),
            ("svc-core", "downstream", 1, (), ("svc-mid",)),
            ("svc-edge", "upstream", 5, ("svc-core", "svc-mid"), ()),
            ("svc-edge", "upstream", 1, ("svc-mid",), ()),
            ("svc-mid", "both", 5, ("svc-core",), ("svc-edge",)),
            ("svc-leaf", "both", 5, (), ()),
        ],
    )
    def test_traverses_dependencies_by_direction_and_depth(
        self,
        store: OntologyStore,
        root: str,
        direction: Any,
        depth: int,
        expected_up: tuple[str, ...],
        expected_down: tuple[str, ...],
    ) -> None:
        store.load_dataset(make_mini_dataset(), BASE_TIME)

        result = store.traverse_dependencies(root, depth=depth, direction=direction)

        assert result.root_service_id == root
        assert result.upstream_service_ids == expected_up
        assert result.downstream_service_ids == expected_down

    def test_traversal_handles_cycles_without_infinite_loop_or_self_inclusion(
        self, store: OntologyStore
    ) -> None:
        base = make_mini_dataset()
        cyclic_deps = (
            *base.service_dependencies,
            ServiceDependency("svc-core", "svc-edge"),
        )
        store.load_dataset(
            make_mini_dataset(service_dependencies=cyclic_deps), BASE_TIME
        )

        result = store.traverse_dependencies("svc-core", depth=10, direction="both")

        assert result.upstream_service_ids == ("svc-edge", "svc-mid")
        assert result.downstream_service_ids == ("svc-edge", "svc-mid")

    def test_traversal_excludes_root_incidents_and_includes_root_subscribers(
        self, store: OntologyStore
    ) -> None:
        store.load_dataset(make_mini_dataset(), BASE_TIME)

        result = store.traverse_dependencies(
            "svc-edge", depth=5, direction="upstream"
        )

        assert tuple(c.customer_id for c in result.impacted_customers) == (
            "c-ent",
            "c-std",
        )
        linked_ids = {i.incident_id for i in result.linked_incidents}
        assert "inc-old-edge" not in linked_ids
        assert "inc-hist-core" in linked_ids
        assert result.metrics.cross_partition is True

    def test_isolated_service_traversal_stays_single_partition(
        self, store: OntologyStore
    ) -> None:
        store.load_dataset(make_mini_dataset(), BASE_TIME)

        result = store.traverse_dependencies("svc-leaf", depth=5, direction="both")

        assert result.linked_incidents == ()
        assert result.metrics.cross_partition is False

    @pytest.mark.parametrize(
        ("service_id", "depth", "direction", "exc_type"),
        [
            ("", 2, "both", ValueError),
            ("svc-missing", 2, "both", EntityNotFoundError),
            ("svc-core", 0, "both", ValueError),
            ("svc-core", -1, "both", ValueError),
            ("svc-core", True, "both", ValueError),
            ("svc-core", 2, "sideways", ValueError),
        ],
    )
    def test_traversal_rejects_invalid_arguments(
        self,
        store: OntologyStore,
        service_id: str,
        depth: Any,
        direction: Any,
        exc_type: type[Exception],
    ) -> None:
        store.load_dataset(make_mini_dataset(), BASE_TIME)

        with pytest.raises(exc_type):
            store.traverse_dependencies(service_id, depth=depth, direction=direction)


class TestRunbookHybridSearch:
    def test_find_runbooks_ranks_matching_symptoms_within_single_partition(
        self, store: OntologyStore
    ) -> None:
        base = make_mini_dataset()
        extra_rb = Runbook(
            "rb-core-tls",
            "svc-core",
            "Core TLS Renewal",
            "TLS certificate expiry and 502 Bad Gateway handshake failures",
            "1. Renew cert",
            "1.1",
        )
        store.load_dataset(
            make_mini_dataset(runbooks=(*base.runbooks, extra_rb)), BASE_TIME
        )

        result = store.find_runbooks(
            "svc-core", "TLS certificate expiry 502 handshake", top_k=2
        )

        assert result.service_id == "svc-core"
        assert len(result.matches) == 2
        assert result.matches[0].runbook.runbook_id == "rb-core-tls"
        assert result.matches[0].score > result.matches[1].score
        assert result.metrics.cross_partition is False

    def test_find_runbooks_isolates_partition_from_other_services(
        self, store: OntologyStore
    ) -> None:
        store.load_dataset(make_mini_dataset(), BASE_TIME)

        # Query matches svc-mid's symptom ("502") but must stay inside svc-core.
        result = store.find_runbooks("svc-core", "Mid RB 502", top_k=5)

        assert tuple(m.runbook.runbook_id for m in result.matches) == ("rb-core",)

    def test_find_runbooks_breaks_score_ties_by_runbook_id_asc(
        self, store: OntologyStore
    ) -> None:
        base = make_mini_dataset()
        rb_z = Runbook("rb-z", "svc-leaf", "Same Title", "Same 503", "1. Fix", "1.0")
        rb_a = Runbook("rb-a", "svc-leaf", "Same Title", "Same 503", "1. Fix", "1.0")
        store.load_dataset(
            make_mini_dataset(runbooks=(*base.runbooks, rb_z, rb_a)), BASE_TIME
        )

        result = store.find_runbooks("svc-leaf", "503", top_k=2)

        assert tuple(m.runbook.runbook_id for m in result.matches) == ("rb-a", "rb-z")

    def test_find_runbooks_truncates_results_to_top_k(
        self, store: OntologyStore
    ) -> None:
        base = make_mini_dataset()
        extra_rb = Runbook(
            "rb-core-tls",
            "svc-core",
            "Core TLS Renewal",
            "TLS certificate expiry and 502 Bad Gateway",
            "1. Renew cert",
            "1.1",
        )
        store.load_dataset(
            make_mini_dataset(runbooks=(*base.runbooks, extra_rb)), BASE_TIME
        )

        result = store.find_runbooks("svc-core", "TLS certificate expiry", top_k=1)

        assert tuple(m.runbook.runbook_id for m in result.matches) == ("rb-core-tls",)

    def test_find_runbooks_handles_blank_query_and_empty_service(
        self, store: OntologyStore
    ) -> None:
        store.load_dataset(make_mini_dataset(), BASE_TIME)

        empty_res = store.find_runbooks("svc-leaf", "503 errors", top_k=3)
        blank_query = store.find_runbooks("svc-core", "   ", top_k=1)

        assert empty_res.matches == ()
        assert len(blank_query.matches) == 1
        assert 0.0 <= blank_query.matches[0].score <= 1.0

    @pytest.mark.parametrize(
        ("service_id", "symptom_query", "top_k", "exc_type"),
        [
            ("", "503", 3, ValueError),
            ("svc-missing", "503", 3, EntityNotFoundError),
            ("svc-core", None, 3, ValueError),
            ("svc-core", 503, 3, ValueError),
            ("svc-core", "503", 0, ValueError),
            ("svc-core", "503", -2, ValueError),
            ("svc-core", "503", True, ValueError),
        ],
    )
    def test_find_runbooks_rejects_invalid_arguments(
        self,
        store: OntologyStore,
        service_id: str,
        symptom_query: Any,
        top_k: Any,
        exc_type: type[Exception],
    ) -> None:
        store.load_dataset(make_mini_dataset(), BASE_TIME)

        with pytest.raises(exc_type):
            store.find_runbooks(service_id, symptom_query, top_k=top_k)


class TestLiveMutationsAndOptimisticConcurrency:
    def test_log_agent_action_appends_with_defaults_and_avoids_id_collision(
        self, store: OntologyStore
    ) -> None:
        base = make_mini_dataset()
        preexisting = AgentAction(
            "act-op-001",
            "inc-breach",
            "ag-0",
            ActionType.NOTE,
            "Seeded op id",
            "LOGGED",
            BASE_TIME - timedelta(minutes=1),
        )
        store.load_dataset(
            make_mini_dataset(agent_actions=(*base.agent_actions, preexisting)),
            BASE_TIME,
        )

        action, metrics = store.log_agent_action(
            "inc-breach", ActionType.MITIGATE, "Restarted pods", "SUCCESS"
        )
        ctx = store.get_incident_context("inc-breach")

        assert action.action_id != "act-op-001"
        assert action.agent_id == DEFAULT_AGENT_ID
        assert action.executed_at == BASE_TIME
        assert metrics.cross_partition is False
        assert ctx.recent_actions[-1] == action

    def test_log_agent_action_persists_explicit_metadata_without_rotating_etag(
        self, store: OntologyStore
    ) -> None:
        store.load_dataset(make_mini_dataset(), BASE_TIME)
        prior_etag = store.get_incident_context("inc-breach").etag
        custom_time = BASE_TIME + timedelta(minutes=2)

        action, metrics = store.log_agent_action(
            "inc-breach",
            ActionType.DIAGNOSE,
            "Checked Redis saturation",
            "IDENTIFIED",
            agent_id="agent-custom-9",
            executed_at=custom_time,
        )
        ctx = store.get_incident_context("inc-breach", as_of=custom_time)

        assert action.agent_id == "agent-custom-9"
        assert action.executed_at == custom_time
        assert metrics.cross_partition is False
        assert ctx.etag == prior_etag
        assert ctx.recent_actions[-1] == action

    @pytest.mark.parametrize(
        (
            "incident_id",
            "action_type",
            "summary",
            "outcome",
            "agent_id",
            "executed_at",
            "exc_type",
        ),
        [
            ("", ActionType.NOTE, "Sum", "OK", "ag", None, ValueError),
            ("inc-breach", ActionType.NOTE, " ", "OK", "ag", None, ValueError),
            ("inc-breach", ActionType.NOTE, "Sum", "", "ag", None, ValueError),
            ("inc-breach", ActionType.NOTE, "Sum", "OK", " ", None, ValueError),
            ("inc-breach", "MITIGATE", "Sum", "OK", "ag", None, ValueError),
            (
                "inc-breach",
                ActionType.NOTE,
                "Sum",
                "OK",
                "ag",
                datetime(2026, 12, 1, 12, 0),
                ValueError,
            ),
            (
                "inc-missing",
                ActionType.NOTE,
                "Sum",
                "OK",
                "ag",
                None,
                EntityNotFoundError,
            ),
        ],
    )
    def test_log_agent_action_rejects_invalid_inputs(
        self,
        store: OntologyStore,
        incident_id: str,
        action_type: Any,
        summary: str,
        outcome: str,
        agent_id: str,
        executed_at: datetime | None,
        exc_type: type[Exception],
    ) -> None:
        store.load_dataset(make_mini_dataset(), BASE_TIME)

        with pytest.raises(exc_type):
            store.log_agent_action(
                incident_id,
                action_type,
                summary,
                outcome,
                agent_id=agent_id,
                executed_at=executed_at,
            )

    def test_update_incident_status_rotates_etag_and_rejects_stale_etag_412(
        self, store: OntologyStore
    ) -> None:
        store.load_dataset(make_mini_dataset(), BASE_TIME)
        agent_a_ctx = store.get_incident_context("inc-breach")
        agent_b_ctx = store.get_incident_context("inc-breach")
        assert agent_a_ctx.etag == agent_b_ctx.etag

        updated, metrics = store.update_incident_status(
            "inc-breach", IncidentStatus.MITIGATED, agent_a_ctx.etag
        )

        assert updated.incident.status is IncidentStatus.MITIGATED
        assert updated.etag != agent_a_ctx.etag
        assert metrics.cross_partition is False

        with pytest.raises(ConcurrencyConflictError) as exc_info:
            store.update_incident_status(
                "inc-breach", IncidentStatus.INVESTIGATING, agent_b_ctx.etag
            )

        assert exc_info.value.status_code == CONFLICT_HTTP_STATUS
        assert exc_info.value.incident_id == "inc-breach"
        assert exc_info.value.expected_etag == agent_b_ctx.etag
        assert (
            store.get_incident_context("inc-breach").incident.status
            is IncidentStatus.MITIGATED
        )

    def test_update_incident_status_supports_chained_resolve_and_reopen(
        self, store: OntologyStore
    ) -> None:
        store.load_dataset(make_mini_dataset(), BASE_TIME)
        etag_1 = store.get_incident_context("inc-breach").etag

        resolved, _ = store.update_incident_status(
            "inc-breach",
            IncidentStatus.RESOLVED,
            etag_1,
            resolved_at=BASE_TIME + timedelta(minutes=5),
        )
        active_while_resolved = {
            r.incident.incident_id for r in store.list_active_incidents()[0]
        }
        reopened, _ = store.update_incident_status(
            "inc-breach", IncidentStatus.INVESTIGATING, resolved.etag
        )
        active_after_reopen = {
            r.incident.incident_id for r in store.list_active_incidents()[0]
        }

        assert resolved.incident.resolved_at == BASE_TIME + timedelta(minutes=5)
        assert "inc-breach" not in active_while_resolved
        assert reopened.etag not in {etag_1, resolved.etag}
        assert reopened.incident.status is IncidentStatus.INVESTIGATING
        assert reopened.incident.resolved_at is None
        assert "inc-breach" in active_after_reopen

    @pytest.mark.parametrize(
        ("incident_id", "new_status", "etag", "resolved_at", "exc_type"),
        [
            ("", IncidentStatus.MITIGATED, "e1", None, ValueError),
            ("inc-breach", IncidentStatus.MITIGATED, " ", None, ValueError),
            ("inc-breach", "MITIGATED", "e1", None, ValueError),
            ("inc-breach", IncidentStatus.RESOLVED, "e1", None, ValueError),
            (
                "inc-breach",
                IncidentStatus.RESOLVED,
                "e1",
                datetime(2026, 12, 1, 12, 5),
                ValueError,
            ),
            (
                "inc-breach",
                IncidentStatus.MITIGATED,
                "e1",
                BASE_TIME,
                ValueError,
            ),
            ("inc-missing", IncidentStatus.MITIGATED, "e1", None, EntityNotFoundError),
        ],
    )
    def test_update_incident_status_rejects_invalid_arguments(
        self,
        store: OntologyStore,
        incident_id: str,
        new_status: Any,
        etag: str,
        resolved_at: datetime | None,
        exc_type: type[Exception],
    ) -> None:
        store.load_dataset(make_mini_dataset(), BASE_TIME)

        with pytest.raises(exc_type):
            store.update_incident_status(
                incident_id, new_status, etag, resolved_at=resolved_at
            )

    def test_update_incident_status_rejects_pre_open_resolved_at(
        self, store: OntologyStore
    ) -> None:
        ds = make_mini_dataset()
        store.load_dataset(ds, BASE_TIME)
        etag = store.get_incident_context("inc-breach").etag

        with pytest.raises(ValueError, match="resolved_at"):
            store.update_incident_status(
                "inc-breach",
                IncidentStatus.RESOLVED,
                etag,
                resolved_at=ds.incidents[0].opened_at - timedelta(minutes=1),
            )

    def test_update_incident_status_prefers_value_error_over_stale_etag(
        self, store: OntologyStore
    ) -> None:
        ds = make_mini_dataset()
        store.load_dataset(ds, BASE_TIME)

        with pytest.raises(ValueError, match="resolved_at"):
            store.update_incident_status(
                "inc-breach",
                IncidentStatus.RESOLVED,
                '"stale-etag"',
                resolved_at=ds.incidents[0].opened_at - timedelta(minutes=1),
            )


class TestQueriesAndServiceListing:
    def test_list_services_returns_sorted_services_with_cross_partition_metrics(
        self, store: OntologyStore
    ) -> None:
        store.load_dataset(make_mini_dataset(), BASE_TIME)

        services, metrics = store.list_services()

        assert tuple(s.service_id for s in services) == (
            "svc-core",
            "svc-edge",
            "svc-leaf",
            "svc-mid",
        )
        assert metrics.cross_partition is True

    def test_query_incidents_returns_all_sorted_when_unfiltered(
        self, store: OntologyStore
    ) -> None:
        ds = make_mini_dataset()
        store.load_dataset(ds, BASE_TIME)

        incidents, metrics = store.query_incidents()

        assert tuple(i.incident_id for i in incidents) == tuple(
            sorted(i.incident_id for i in ds.incidents)
        )
        assert metrics.cross_partition is True

    def test_query_incidents_filters_across_partitions(
        self, store: OntologyStore
    ) -> None:
        store.load_dataset(make_mini_dataset(), BASE_TIME)

        matches, metrics = store.query_incidents(
            service_id="svc-core",
            severity=IncidentSeverity.P1,
            status=IncidentStatus.RESOLVED,
            root_cause="Mode A",
        )
        no_matches, _ = store.query_incidents(root_cause="Nonexistent Mode")

        assert tuple(inc.incident_id for inc in matches) == ("inc-hist-core",)
        assert no_matches == ()
        assert metrics.cross_partition is True

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"service_id": ""},
            {"root_cause": "   "},
            {"severity": "P1"},
            {"status": "OPEN"},
        ],
    )
    def test_query_incidents_rejects_invalid_filters(
        self, store: OntologyStore, kwargs: dict[str, Any]
    ) -> None:
        store.load_dataset(make_mini_dataset(), BASE_TIME)

        with pytest.raises(ValueError):
            store.query_incidents(**kwargs)

    def test_query_agent_actions_supports_single_and_cross_partition_modes(
        self, store: OntologyStore
    ) -> None:
        store.load_dataset(make_mini_dataset(), BASE_TIME)

        single, single_metrics = store.query_agent_actions(
            incident_id="inc-breach", action_type=ActionType.ESCALATE
        )
        unknown, unknown_metrics = store.query_agent_actions(incident_id="inc-none")
        cross, cross_metrics = store.query_agent_actions(
            action_type=ActionType.ESCALATE
        )

        assert tuple(a.action_id for a in single) == ("a-2",)
        assert single_metrics.cross_partition is False
        assert unknown == ()
        assert unknown_metrics.cross_partition is False
        assert tuple(a.action_id for a in cross) == ("a-old", "a-2")
        assert cross_metrics.cross_partition is True

    @pytest.mark.parametrize(
        "kwargs",
        [{"incident_id": ""}, {"incident_id": "   "}, {"action_type": "ESCALATE"}],
    )
    def test_query_agent_actions_rejects_invalid_filters(
        self, store: OntologyStore, kwargs: dict[str, Any]
    ) -> None:
        store.load_dataset(make_mini_dataset(), BASE_TIME)

        with pytest.raises(ValueError):
            store.query_agent_actions(**kwargs)


class TestGeneratedGroundTruthParity:
    def test_generated_dataset_matches_ground_truth_active_p1_context(
        self, store: OntologyStore
    ) -> None:
        dataset = generate_dataset()
        cfg = GroundTruthConfig(reference_time=DEFAULT_REFERENCE_TIME)
        gt = compute_ground_truth(dataset, cfg)
        store.load_dataset(dataset, DEFAULT_REFERENCE_TIME)

        active, _ = store.list_active_incidents()
        oldest_p1 = next(
            r.incident for r in active if r.incident.severity is IncidentSeverity.P1
        )
        ctx = store.get_incident_context(oldest_p1.incident_id)

        assert ctx.incident.incident_id == gt.active_p1_context.incident_id
        assert ctx.service.service_id == gt.active_p1_context.service_id
        assert ctx.sla.sla_id == gt.active_p1_context.sla_id
        assert (
            tuple(c.customer_id for c in ctx.impacted_customers)
            == gt.active_p1_context.impacted_customer_ids
        )

    def test_generated_dataset_matches_ground_truth_sla_response_states(
        self, store: OntologyStore
    ) -> None:
        dataset = generate_dataset()
        cfg = GroundTruthConfig(reference_time=DEFAULT_REFERENCE_TIME)
        gt = compute_ground_truth(dataset, cfg)
        store.load_dataset(dataset, DEFAULT_REFERENCE_TIME)

        active, _ = store.list_active_incidents()
        actual_states = {
            r.incident.incident_id: store.get_incident_context(
                r.incident.incident_id
            ).sla_response_state
            for r in active
        }

        assert actual_states == gt.sla_response_states

    def test_generated_dataset_matches_ground_truth_downstream_impact(
        self, store: OntologyStore
    ) -> None:
        dataset = generate_dataset()
        cfg = GroundTruthConfig(reference_time=DEFAULT_REFERENCE_TIME)
        gt = compute_ground_truth(dataset, cfg)
        store.load_dataset(dataset, DEFAULT_REFERENCE_TIME)

        down = store.traverse_dependencies(
            cfg.core_service_id, depth=10, direction="downstream"
        )
        enterprise_ids = tuple(
            c.customer_id
            for c in down.impacted_customers
            if c.tier is CustomerTier.ENTERPRISE
        )

        assert down.downstream_service_ids == gt.downstream_service_ids
        assert enterprise_ids == gt.impacted_enterprise_customer_ids

    def test_generated_dataset_matches_ground_truth_upstream_runbooks(
        self, store: OntologyStore
    ) -> None:
        dataset = generate_dataset()
        cfg = GroundTruthConfig(reference_time=DEFAULT_REFERENCE_TIME)
        gt = compute_ground_truth(dataset, cfg)
        store.load_dataset(dataset, DEFAULT_REFERENCE_TIME)

        up = store.traverse_dependencies(
            cfg.failing_service_id, depth=10, direction="upstream"
        )
        resolved_rbs = tuple(
            sorted(
                {
                    inc.runbook_id
                    for inc in up.linked_incidents
                    if inc.status is IncidentStatus.RESOLVED
                    and inc.runbook_id is not None
                }
            )
        )

        assert resolved_rbs == gt.upstream_resolved_runbook_ids
