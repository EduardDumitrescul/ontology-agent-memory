"""Behavior-matrix unit tests for JSON and CSV dataset exporters."""

import csv
import json
from dataclasses import fields
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from agent_memory.data.exporters import (
    JSON_FILENAME,
    export_dataset_csv,
    export_dataset_json,
)
from agent_memory.data.generator import generate_dataset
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
)

BASE_TIME = datetime(2026, 12, 1, 12, 0, 0, tzinfo=UTC)

ALL_COLLECTION_MODELS: list[tuple[str, type[Any]]] = [
    ("customers", Customer),
    ("slas", SLA),
    ("services", Service),
    ("subscriptions", Subscription),
    ("service_dependencies", ServiceDependency),
    ("runbooks", Runbook),
    ("incidents", Incident),
    ("agent_actions", AgentAction),
]


def make_empty_dataset() -> OntologyDataset:
    return OntologyDataset(
        customers=(),
        slas=(),
        services=(),
        subscriptions=(),
        service_dependencies=(),
        runbooks=(),
        incidents=(),
        agent_actions=(),
    )


def make_fidelity_dataset() -> OntologyDataset:
    return OntologyDataset(
        customers=(Customer("cust-1", "Acme", CustomerTier.ENTERPRISE, "eu-west"),),
        slas=(SLA("sla-1", CustomerTier.ENTERPRISE, 15, 60, "#ops"),),
        services=(
            Service("svc-1", "Auth API", ServiceCriticality.TIER_0, "core", "sla-1"),
            Service("svc-2", "Gateway", ServiceCriticality.TIER_0, "edge", "sla-1"),
        ),
        subscriptions=(Subscription("cust-1", "svc-1"),),
        service_dependencies=(ServiceDependency("svc-2", "svc-1"),),
        runbooks=(
            Runbook(
                runbook_id="rb-1",
                service_id="svc-1",
                title="Mitigate cache",
                symptoms="503 errors, timeouts",
                steps_markdown="1. Check Redis.\n2. Flush cache.\n3. Restart pods.",
                version="1.0",
            ),
        ),
        incidents=(
            Incident(
                incident_id="inc-1",
                service_id="svc-1",
                severity=IncidentSeverity.P1,
                status=IncidentStatus.OPEN,
                opened_at=BASE_TIME,
                resolved_at=None,
                root_cause="Cache exhaustion",
                runbook_id=None,
            ),
        ),
        agent_actions=(
            AgentAction(
                action_id="act-1",
                incident_id="inc-1",
                agent_id="agent-1",
                action_type=ActionType.DIAGNOSE,
                summary="Checked Redis",
                outcome="IDENTIFIED",
                executed_at=BASE_TIME,
            ),
        ),
    )


class TestExportDatasetJson:
    def test_exports_all_dataset_collections_with_matching_counts(
        self, tmp_path: Path
    ) -> None:
        dataset = generate_dataset()
        out_dir = tmp_path / "nested" / "json"

        json_path = export_dataset_json(dataset, out_dir)
        raw_text = json_path.read_text(encoding="utf-8")
        payload = json.loads(raw_text)

        expected_keys = {f.name for f in fields(OntologyDataset)}
        assert json_path.name == JSON_FILENAME
        assert raw_text.endswith("\n")
        assert set(payload) == expected_keys
        for name in expected_keys:
            assert len(payload[name]) == len(getattr(dataset, name))

    def test_preserves_datetimes_enums_nulls_and_multiline_text(
        self, tmp_path: Path
    ) -> None:
        dataset = make_fidelity_dataset()

        json_path = export_dataset_json(dataset, tmp_path)
        payload = json.loads(json_path.read_text(encoding="utf-8"))

        inc = payload["incidents"][0]
        rb = payload["runbooks"][0]
        assert inc["severity"] == "P1"
        assert inc["status"] == "OPEN"
        assert inc["opened_at"] == "2026-12-01T12:00:00+00:00"
        assert inc["resolved_at"] is None
        assert inc["runbook_id"] is None
        assert rb["steps_markdown"] == (
            "1. Check Redis.\n2. Flush cache.\n3. Restart pods."
        )

    @pytest.mark.parametrize("collection_name", [n for n, _ in ALL_COLLECTION_MODELS])
    def test_exports_empty_arrays_for_all_empty_collections(
        self, tmp_path: Path, collection_name: str
    ) -> None:
        json_path = export_dataset_json(make_empty_dataset(), tmp_path)
        payload = json.loads(json_path.read_text(encoding="utf-8"))

        assert payload[collection_name] == []

    def test_overwrites_existing_json_export_cleanly(self, tmp_path: Path) -> None:
        export_dataset_json(generate_dataset(), tmp_path)
        json_path = export_dataset_json(make_empty_dataset(), tmp_path)
        payload = json.loads(json_path.read_text(encoding="utf-8"))

        assert payload["incidents"] == []

    def test_fails_fast_when_output_dir_is_an_existing_file(
        self, tmp_path: Path
    ) -> None:
        blocking_file = tmp_path / "not_a_dir"
        blocking_file.write_text("occupied", encoding="utf-8")

        with pytest.raises(FileExistsError):
            export_dataset_json(make_empty_dataset(), blocking_file)


class TestExportDatasetCsv:
    def test_exports_all_dataset_collections_with_matching_counts(
        self, tmp_path: Path
    ) -> None:
        dataset = generate_dataset()
        out_dir = tmp_path / "nested" / "csv"

        paths = export_dataset_csv(dataset, out_dir)
        by_name = {p.stem: p for p in paths}
        expected_tables = {f.name for f in fields(OntologyDataset)}

        assert set(by_name) == expected_tables
        for name in expected_tables:
            with by_name[name].open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            assert len(rows) == len(getattr(dataset, name))

    def test_preserves_datetimes_enums_nulls_and_multiline_markdown(
        self, tmp_path: Path
    ) -> None:
        dataset = make_fidelity_dataset()
        paths = export_dataset_csv(dataset, tmp_path)
        by_name = {p.stem: p for p in paths}

        with by_name["incidents"].open(encoding="utf-8", newline="") as handle:
            inc = list(csv.DictReader(handle))[0]
        with by_name["runbooks"].open(encoding="utf-8", newline="") as handle:
            rb = list(csv.DictReader(handle))[0]

        assert inc["severity"] == "P1"
        assert inc["status"] == "OPEN"
        assert inc["opened_at"] == "2026-12-01T12:00:00+00:00"
        assert inc["resolved_at"] == ""
        assert inc["runbook_id"] == ""
        assert rb["steps_markdown"] == (
            "1. Check Redis.\n2. Flush cache.\n3. Restart pods."
        )

    @pytest.mark.parametrize(("collection_name", "model_cls"), ALL_COLLECTION_MODELS)
    def test_writes_exact_headers_and_zero_rows_for_all_empty_collections(
        self,
        tmp_path: Path,
        collection_name: str,
        model_cls: type[Any],
    ) -> None:
        paths = export_dataset_csv(make_empty_dataset(), tmp_path)
        by_name = {p.stem: p for p in paths}

        with by_name[collection_name].open(encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            assert reader.fieldnames == [f.name for f in fields(model_cls)]
            assert list(reader) == []

    def test_overwrites_existing_csv_exports_cleanly(self, tmp_path: Path) -> None:
        export_dataset_csv(generate_dataset(), tmp_path)
        paths = export_dataset_csv(make_empty_dataset(), tmp_path)
        by_name = {p.stem: p for p in paths}

        with by_name["incidents"].open(encoding="utf-8", newline="") as handle:
            assert list(csv.DictReader(handle)) == []

    def test_fails_fast_when_output_dir_is_an_existing_file(
        self, tmp_path: Path
    ) -> None:
        blocking_file = tmp_path / "not_a_dir"
        blocking_file.write_text("occupied", encoding="utf-8")

        with pytest.raises(FileExistsError):
            export_dataset_csv(make_empty_dataset(), blocking_file)
