"""Behavior-matrix unit tests for ontology domain models."""

from dataclasses import FrozenInstanceError
from datetime import UTC, datetime, timedelta

import pytest

from agent_memory.data.models import (
    SLA,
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
    ontology_schema_summary,
    serialize_record,
)

BASE_TIME = datetime(2026, 12, 1, 12, 0, 0, tzinfo=UTC)


def make_customer(**overrides: object) -> Customer:
    defaults: dict[str, object] = {
        "customer_id": "cust-01",
        "name": "Acme",
        "tier": CustomerTier.ENTERPRISE,
        "region": "eu-west",
    }
    defaults.update(overrides)
    return Customer(**defaults)  # type: ignore[arg-type]


def make_sla(**overrides: object) -> SLA:
    defaults: dict[str, object] = {
        "sla_id": "sla-ent",
        "tier": CustomerTier.ENTERPRISE,
        "response_target_min": 15,
        "resolution_target_min": 60,
        "escalation_channel": "#sev1",
    }
    defaults.update(overrides)
    return SLA(**defaults)  # type: ignore[arg-type]


def make_service(**overrides: object) -> Service:
    defaults: dict[str, object] = {
        "service_id": "svc-auth",
        "name": "Auth API",
        "criticality": ServiceCriticality.TIER_0,
        "owner_team": "identity",
        "sla_id": "sla-ent",
    }
    defaults.update(overrides)
    return Service(**defaults)  # type: ignore[arg-type]


def make_runbook(**overrides: object) -> Runbook:
    defaults: dict[str, object] = {
        "runbook_id": "rb-01",
        "service_id": "svc-auth",
        "title": "Mitigate token cache",
        "symptoms": "503 login errors",
        "steps_markdown": "1. Flush cache",
        "version": "1.0",
    }
    defaults.update(overrides)
    return Runbook(**defaults)  # type: ignore[arg-type]


def make_incident(**overrides: object) -> Incident:
    defaults: dict[str, object] = {
        "incident_id": "inc-001",
        "service_id": "svc-auth",
        "severity": IncidentSeverity.P1,
        "status": IncidentStatus.OPEN,
        "opened_at": BASE_TIME,
        "resolved_at": None,
        "root_cause": "Token cache exhaustion",
        "runbook_id": "rb-01",
    }
    defaults.update(overrides)
    return Incident(**defaults)  # type: ignore[arg-type]


def make_agent_action(**overrides: object) -> AgentAction:
    defaults: dict[str, object] = {
        "action_id": "act-001",
        "incident_id": "inc-001",
        "agent_id": "agent-1",
        "action_type": ActionType.MITIGATE,
        "summary": "Flushed cache",
        "outcome": "SUCCESS",
        "executed_at": BASE_TIME,
    }
    defaults.update(overrides)
    return AgentAction(**defaults)  # type: ignore[arg-type]


class TestCustomer:
    def test_constructs_valid_customer(self) -> None:
        customer = make_customer()
        assert customer.customer_id == "cust-01"
        assert customer.tier is CustomerTier.ENTERPRISE

    def test_is_immutable(self) -> None:
        customer = make_customer()
        with pytest.raises(FrozenInstanceError):
            customer.name = "Mutated"  # type: ignore[misc]

    @pytest.mark.parametrize("field", ["customer_id", "name", "region"])
    @pytest.mark.parametrize("bad_value", ["", "   "])
    def test_rejects_empty_required_field(self, field: str, bad_value: str) -> None:
        with pytest.raises(ValueError, match=field):
            make_customer(**{field: bad_value})


class TestSLA:
    @pytest.mark.parametrize(("response_min", "resolution_min"), [(1, 1), (15, 60)])
    def test_accepts_valid_and_equal_targets(
        self,
        response_min: int,
        resolution_min: int,
    ) -> None:
        sla = make_sla(
            response_target_min=response_min,
            resolution_target_min=resolution_min,
        )
        assert sla.response_target_min == response_min
        assert sla.resolution_target_min == resolution_min

    @pytest.mark.parametrize(
        ("response_min", "resolution_min"),
        [(0, 60), (-5, 60), (30, 15)],
    )
    def test_rejects_invalid_targets(
        self,
        response_min: int,
        resolution_min: int,
    ) -> None:
        with pytest.raises(ValueError):
            make_sla(
                response_target_min=response_min,
                resolution_target_min=resolution_min,
            )

    @pytest.mark.parametrize("field", ["sla_id", "escalation_channel"])
    @pytest.mark.parametrize("bad_value", ["", "   "])
    def test_rejects_empty_required_field(self, field: str, bad_value: str) -> None:
        with pytest.raises(ValueError, match=field):
            make_sla(**{field: bad_value})


class TestService:
    def test_constructs_valid_service(self) -> None:
        service = make_service()
        assert service.service_id == "svc-auth"
        assert service.criticality is ServiceCriticality.TIER_0

    @pytest.mark.parametrize("field", ["service_id", "name", "owner_team", "sla_id"])
    @pytest.mark.parametrize("bad_value", ["", "   "])
    def test_rejects_empty_required_field(self, field: str, bad_value: str) -> None:
        with pytest.raises(ValueError, match=field):
            make_service(**{field: bad_value})


class TestSubscription:
    def test_constructs_valid_subscription(self) -> None:
        sub = Subscription(customer_id="cust-01", service_id="svc-auth")
        assert sub.customer_id == "cust-01"
        assert sub.service_id == "svc-auth"

    @pytest.mark.parametrize(
        ("customer_id", "service_id"),
        [("", "svc-auth"), ("   ", "svc-auth"), ("cust-01", ""), ("cust-01", "   ")],
    )
    def test_rejects_empty_ids(self, customer_id: str, service_id: str) -> None:
        with pytest.raises(ValueError):
            Subscription(customer_id=customer_id, service_id=service_id)


class TestServiceDependency:
    def test_constructs_valid_dependency(self) -> None:
        dep = ServiceDependency(
            service_id="svc-gateway", depends_on_service_id="svc-auth"
        )
        assert dep.service_id == "svc-gateway"
        assert dep.depends_on_service_id == "svc-auth"

    def test_rejects_self_loop(self) -> None:
        with pytest.raises(ValueError, match="depend on itself"):
            ServiceDependency(service_id="svc-auth", depends_on_service_id="svc-auth")

    @pytest.mark.parametrize(
        ("service_id", "depends_on_service_id"),
        [
            ("", "svc-auth"),
            ("   ", "svc-auth"),
            ("svc-gateway", ""),
            ("svc-gateway", "   "),
        ],
    )
    def test_rejects_empty_ids(
        self,
        service_id: str,
        depends_on_service_id: str,
    ) -> None:
        with pytest.raises(ValueError):
            ServiceDependency(
                service_id=service_id,
                depends_on_service_id=depends_on_service_id,
            )


class TestRunbook:
    def test_constructs_valid_runbook(self) -> None:
        runbook = make_runbook()
        assert runbook.runbook_id == "rb-01"
        assert runbook.version == "1.0"

    @pytest.mark.parametrize(
        "field",
        ["runbook_id", "service_id", "title", "symptoms", "steps_markdown", "version"],
    )
    @pytest.mark.parametrize("bad_value", ["", "   "])
    def test_rejects_empty_required_field(self, field: str, bad_value: str) -> None:
        with pytest.raises(ValueError, match=field):
            make_runbook(**{field: bad_value})


class TestIncident:
    @pytest.mark.parametrize(
        ("status", "resolved_at"),
        [
            (IncidentStatus.OPEN, None),
            (IncidentStatus.INVESTIGATING, None),
            (IncidentStatus.MITIGATED, None),
            (IncidentStatus.RESOLVED, BASE_TIME),
            (IncidentStatus.RESOLVED, BASE_TIME + timedelta(minutes=30)),
        ],
    )
    def test_accepts_valid_status_and_timestamps(
        self,
        status: IncidentStatus,
        resolved_at: datetime | None,
    ) -> None:
        incident = make_incident(status=status, resolved_at=resolved_at)
        assert incident.status is status
        assert incident.resolved_at == resolved_at

    @pytest.mark.parametrize(
        ("status", "resolved_at"),
        [
            (IncidentStatus.RESOLVED, None),
            (IncidentStatus.RESOLVED, BASE_TIME - timedelta(minutes=1)),
            (IncidentStatus.OPEN, BASE_TIME - timedelta(minutes=5)),
        ],
    )
    def test_rejects_invalid_timestamps_or_status(
        self,
        status: IncidentStatus,
        resolved_at: datetime | None,
    ) -> None:
        with pytest.raises(ValueError):
            make_incident(status=status, resolved_at=resolved_at)

    @pytest.mark.parametrize("field", ["incident_id", "service_id", "root_cause"])
    @pytest.mark.parametrize("bad_value", ["", "   "])
    def test_rejects_empty_required_field(self, field: str, bad_value: str) -> None:
        with pytest.raises(ValueError, match=field):
            make_incident(**{field: bad_value})


class TestAgentAction:
    def test_constructs_valid_action(self) -> None:
        action = make_agent_action()
        assert action.action_id == "act-001"
        assert action.action_type is ActionType.MITIGATE

    @pytest.mark.parametrize(
        "field",
        ["action_id", "incident_id", "agent_id", "summary", "outcome"],
    )
    @pytest.mark.parametrize("bad_value", ["", "   "])
    def test_rejects_empty_required_field(self, field: str, bad_value: str) -> None:
        with pytest.raises(ValueError, match=field):
            make_agent_action(**{field: bad_value})


class TestOntologyDataset:
    def test_bundles_all_entity_and_join_tuples(self) -> None:
        customer = make_customer()
        sla = make_sla()
        service = make_service()
        subscription = Subscription(customer.customer_id, service.service_id)
        dependency = ServiceDependency("svc-gateway", service.service_id)
        runbook = make_runbook()
        incident = make_incident()
        action = make_agent_action()

        dataset = OntologyDataset(
            customers=(customer,),
            slas=(sla,),
            services=(service,),
            subscriptions=(subscription,),
            service_dependencies=(dependency,),
            runbooks=(runbook,),
            incidents=(incident,),
            agent_actions=(action,),
        )

        assert dataset.customers == (customer,)
        assert dataset.subscriptions == (subscription,)
        assert dataset.service_dependencies == (dependency,)


class TestSerializationAndSchema:
    def test_serialize_record_converts_enums_datetimes_and_preserves_none(self) -> None:
        incident = make_incident(resolved_at=None, runbook_id=None)

        serialized = serialize_record(incident)

        assert serialized["severity"] == "P1"
        assert serialized["status"] == "OPEN"
        assert serialized["opened_at"] == "2026-12-01T12:00:00+00:00"
        assert serialized["resolved_at"] is None
        assert serialized["runbook_id"] is None

    def test_ontology_schema_summary_covers_all_entities_relationships_and_enums(
        self,
    ) -> None:
        schema = ontology_schema_summary()

        assert set(schema["entities"]) == {
            "Customer",
            "SLA",
            "Service",
            "Subscription",
            "ServiceDependency",
            "Runbook",
            "Incident",
            "AgentAction",
        }
        assert len(schema["relationships"]) == 7
        assert schema["enums"] == {
            "CustomerTier": ["Enterprise", "Business", "Standard"],
            "ServiceCriticality": ["Tier-0", "Tier-1", "Tier-2"],
            "IncidentSeverity": ["P1", "P2", "P3"],
            "IncidentStatus": ["OPEN", "INVESTIGATING", "MITIGATED", "RESOLVED"],
            "ActionType": ["DIAGNOSE", "MITIGATE", "ESCALATE", "NOTE"],
        }
