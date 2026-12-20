"""Polymorphic `/pk` JSON document codec for `AzureCosmosStore`."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from typing import Any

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
    serialize_record,
)
from agent_memory.operational.store.validation import CATALOG_PARTITION_KEY

META_REF_TIME_ID = "Meta:reference_time"


def build_dataset_documents(
    dataset: OntologyDataset,
    reference_time: datetime,
    embed_fn: Callable[[str], tuple[float, ...]],
) -> list[dict[str, Any]]:
    """Serialize an entire OntologyDataset into polymorphic `/pk` JSON docs."""
    docs: list[dict[str, Any]] = [
        {
            "id": META_REF_TIME_ID,
            "pk": CATALOG_PARTITION_KEY,
            "entity_type": "Metadata",
            "value": reference_time.isoformat(),
        }
    ]
    for customer in dataset.customers:
        docs.append(
            {
                "id": f"Customer:{customer.customer_id}",
                "pk": CATALOG_PARTITION_KEY,
                "entity_type": "Customer",
                **serialize_record(customer),
            }
        )
    for sla in dataset.slas:
        docs.append(
            {
                "id": f"SLA:{sla.sla_id}",
                "pk": CATALOG_PARTITION_KEY,
                "entity_type": "SLA",
                **serialize_record(sla),
            }
        )

    depends_on: dict[str, set[str]] = {}
    depended_on_by: dict[str, set[str]] = {}
    for dep in dataset.service_dependencies:
        depends_on.setdefault(dep.service_id, set()).add(dep.depends_on_service_id)
        depended_on_by.setdefault(dep.depends_on_service_id, set()).add(
            dep.service_id
        )
    subs: dict[str, set[str]] = {}
    for sub in dataset.subscriptions:
        subs.setdefault(sub.service_id, set()).add(sub.customer_id)

    for svc in dataset.services:
        docs.append(
            {
                "id": f"Service:{svc.service_id}",
                "pk": svc.service_id,
                "entity_type": "Service",
                **serialize_record(svc),
                "depends_on": sorted(depends_on.get(svc.service_id, ())),
                "depended_on_by": sorted(depended_on_by.get(svc.service_id, ())),
                "subscribed_customer_ids": sorted(subs.get(svc.service_id, ())),
            }
        )
    for rb in dataset.runbooks:
        text = f"{rb.title}. {rb.symptoms}"
        docs.append(
            {
                "id": f"Runbook:{rb.runbook_id}",
                "pk": rb.service_id,
                "entity_type": "Runbook",
                **serialize_record(rb),
                "search_text": text,
                "embedding": list(embed_fn(text)),
            }
        )
    for inc in dataset.incidents:
        docs.append(serialize_incident_doc(inc))
    for act in dataset.agent_actions:
        docs.append(serialize_action_doc(act))
    return docs


def serialize_incident_doc(incident: Incident) -> dict[str, Any]:
    """Serialize an Incident into its Cosmos DB `/pk = incident_id` document."""
    return {
        "id": f"Incident:{incident.incident_id}",
        "pk": incident.incident_id,
        "entity_type": "Incident",
        **serialize_record(incident),
    }


def serialize_action_doc(action: AgentAction) -> dict[str, Any]:
    """Serialize an AgentAction into its Cosmos DB `/pk = incident_id` document."""
    return {
        "id": f"AgentAction:{action.action_id}",
        "pk": action.incident_id,
        "entity_type": "AgentAction",
        **serialize_record(action),
    }


def parse_customer(doc: dict[str, Any]) -> Customer:
    """Deserialize a Customer document from Cosmos DB JSON."""
    return Customer(
        customer_id=doc["customer_id"],
        name=doc["name"],
        tier=CustomerTier(doc["tier"]),
        region=doc["region"],
    )


def parse_sla(doc: dict[str, Any]) -> SLA:
    """Deserialize an SLA document from Cosmos DB JSON."""
    return SLA(
        sla_id=doc["sla_id"],
        tier=CustomerTier(doc["tier"]),
        response_target_min=int(doc["response_target_min"]),
        resolution_target_min=int(doc["resolution_target_min"]),
        escalation_channel=doc["escalation_channel"],
    )


def parse_service(doc: dict[str, Any]) -> Service:
    """Deserialize a Service document from Cosmos DB JSON."""
    return Service(
        service_id=doc["service_id"],
        name=doc["name"],
        criticality=ServiceCriticality(doc["criticality"]),
        owner_team=doc["owner_team"],
        sla_id=doc["sla_id"],
    )


def parse_runbook(doc: dict[str, Any]) -> Runbook:
    """Deserialize a Runbook document from Cosmos DB JSON."""
    return Runbook(
        runbook_id=doc["runbook_id"],
        service_id=doc["service_id"],
        title=doc["title"],
        symptoms=doc["symptoms"],
        steps_markdown=doc["steps_markdown"],
        version=doc["version"],
    )


def parse_incident(doc: dict[str, Any]) -> Incident:
    """Deserialize an Incident document from Cosmos DB JSON."""
    return Incident(
        incident_id=doc["incident_id"],
        service_id=doc["service_id"],
        severity=IncidentSeverity(doc["severity"]),
        status=IncidentStatus(doc["status"]),
        opened_at=datetime.fromisoformat(doc["opened_at"]),
        resolved_at=(
            datetime.fromisoformat(doc["resolved_at"])
            if doc["resolved_at"] is not None
            else None
        ),
        root_cause=doc["root_cause"],
        runbook_id=doc["runbook_id"],
    )


def parse_action(doc: dict[str, Any]) -> AgentAction:
    """Deserialize an AgentAction document from Cosmos DB JSON."""
    return AgentAction(
        action_id=doc["action_id"],
        incident_id=doc["incident_id"],
        agent_id=doc["agent_id"],
        action_type=ActionType(doc["action_type"]),
        summary=doc["summary"],
        outcome=doc["outcome"],
        executed_at=datetime.fromisoformat(doc["executed_at"]),
    )
