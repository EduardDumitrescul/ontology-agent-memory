"""Typed loader for the static Enterprise IT semantic seed catalog."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agent_memory.data.models import (
    SLA,
    Customer,
    CustomerTier,
    Service,
    ServiceCriticality,
    ServiceDependency,
    Subscription,
)

DEFAULT_CATALOG_PATH = Path(__file__).with_name("seed_catalog.json")


@dataclass(frozen=True, slots=True)
class FailureMode:
    root_cause: str
    symptoms: str
    mitigation_steps: str


@dataclass(frozen=True, slots=True)
class SeedCatalog:
    slas: tuple[SLA, ...]
    customers: tuple[Customer, ...]
    services: tuple[Service, ...]
    subscriptions: tuple[Subscription, ...]
    service_dependencies: tuple[ServiceDependency, ...]
    failure_modes: tuple[FailureMode, ...]
    novel_root_causes: tuple[str, ...]


def load_seed_catalog(path: Path = DEFAULT_CATALOG_PATH) -> SeedCatalog:
    """Load and validate the static Enterprise IT seed catalog from JSON."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    slas = tuple(_parse_sla(item) for item in raw["slas"])
    customers = tuple(_parse_customer(item) for item in raw["customers"])
    services = tuple(_parse_service(item) for item in raw["services"])
    subscriptions = _expand_subscriptions(customers, raw["tier_subscriptions"])
    dependencies = tuple(
        ServiceDependency(
            service_id=item["service_id"],
            depends_on_service_id=item["depends_on_service_id"],
        )
        for item in raw["service_dependencies"]
    )
    failure_modes = tuple(FailureMode(**item) for item in raw["failure_modes"])
    novel_root_causes = tuple(raw["novel_root_causes"])
    if not novel_root_causes:
        raise ValueError("novel_root_causes must contain at least one entry")
    catalog = SeedCatalog(
        slas=slas,
        customers=customers,
        services=services,
        subscriptions=subscriptions,
        service_dependencies=dependencies,
        failure_modes=failure_modes,
        novel_root_causes=novel_root_causes,
    )
    _validate_references(catalog)
    return catalog


def _parse_sla(item: dict[str, Any]) -> SLA:
    return SLA(
        sla_id=item["sla_id"],
        tier=CustomerTier(item["tier"]),
        response_target_min=int(item["response_target_min"]),
        resolution_target_min=int(item["resolution_target_min"]),
        escalation_channel=item["escalation_channel"],
    )


def _parse_customer(item: dict[str, Any]) -> Customer:
    return Customer(
        customer_id=item["customer_id"],
        name=item["name"],
        tier=CustomerTier(item["tier"]),
        region=item["region"],
    )


def _parse_service(item: dict[str, Any]) -> Service:
    return Service(
        service_id=item["service_id"],
        name=item["name"],
        criticality=ServiceCriticality(item["criticality"]),
        owner_team=item["owner_team"],
        sla_id=item["sla_id"],
    )


def _expand_subscriptions(
    customers: tuple[Customer, ...],
    tier_subscriptions: dict[str, list[str]],
) -> tuple[Subscription, ...]:
    return tuple(
        Subscription(customer.customer_id, service_id)
        for customer in customers
        for service_id in tier_subscriptions[customer.tier.value]
    )


def _validate_references(catalog: SeedCatalog) -> None:
    sla_ids = {s.sla_id for s in catalog.slas}
    service_ids = {s.service_id for s in catalog.services}

    if any(s.sla_id not in sla_ids for s in catalog.services):
        raise ValueError("Service references an unknown sla_id")
    if any(sub.service_id not in service_ids for sub in catalog.subscriptions):
        raise ValueError("Subscription references an unknown service_id")
    if any(
        dep.service_id not in service_ids
        or dep.depends_on_service_id not in service_ids
        for dep in catalog.service_dependencies
    ):
        raise ValueError("ServiceDependency references an unknown service_id")
