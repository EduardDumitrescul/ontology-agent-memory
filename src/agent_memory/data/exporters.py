"""JSON and normalized CSV exporters for the synthetic ontology dataset."""

from __future__ import annotations

import csv
import json
from dataclasses import fields
from pathlib import Path
from typing import Any

from agent_memory.data.models import (
    SLA,
    AgentAction,
    Customer,
    Incident,
    OntologyDataset,
    Runbook,
    Service,
    ServiceDependency,
    Subscription,
    serialize_record,
)

JSON_FILENAME = "ontology_dataset.json"

_COLLECTION_SCHEMA: tuple[tuple[str, type[Any]], ...] = (
    ("customers", Customer),
    ("slas", SLA),
    ("services", Service),
    ("subscriptions", Subscription),
    ("service_dependencies", ServiceDependency),
    ("runbooks", Runbook),
    ("incidents", Incident),
    ("agent_actions", AgentAction),
)


def export_dataset_json(dataset: OntologyDataset, output_dir: Path) -> Path:
    """Export all ontology collections to a single JSON file."""
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / JSON_FILENAME
    payload = {
        name: [serialize_record(item) for item in getattr(dataset, name)]
        for name, _ in _COLLECTION_SCHEMA
    }
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return output_path


def export_dataset_csv(dataset: OntologyDataset, output_dir: Path) -> tuple[Path, ...]:
    """Export each entity and join collection to a normalized CSV file."""
    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for name, model_cls in _COLLECTION_SCHEMA:
        path = output_dir / f"{name}.csv"
        fieldnames = [f.name for f in fields(model_cls)]
        rows = [serialize_record(item) for item in getattr(dataset, name)]
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        written.append(path)
    return tuple(written)
