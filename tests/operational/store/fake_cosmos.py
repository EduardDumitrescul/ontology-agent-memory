"""In-memory fake mimicking `azure.cosmos.ContainerProxy` for offline tests."""

from __future__ import annotations

import copy
import re
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping, MutableMapping
from dataclasses import dataclass, field
from typing import Any

_EQ_CLAUSE = re.compile(r"^c\.(\w+)\s*=\s*(@\w+)$")
_NE_CLAUSE = re.compile(r"^c\.(\w+)\s*!=\s*(@\w+)$")
_ARRAY_CONTAINS_CLAUSE = re.compile(r"^ARRAY_CONTAINS\((@\w+),\s*c\.(\w+)\)$")

FAKE_MATCH_CONDITION = "IfNotModified"


class CaseInsensitiveMapping(MutableMapping[str, str]):
    """Minimal MutableMapping (not a dict) mirroring azure.core.CaseInsensitiveDict."""

    def __init__(self, initial: Mapping[str, str] | None = None) -> None:
        self._store: dict[str, tuple[str, str]] = {}
        if initial is not None:
            for key, value in initial.items():
                self[key] = value

    def __getitem__(self, key: str) -> str:
        return self._store[key.lower()][1]

    def __setitem__(self, key: str, value: str) -> None:
        self._store[key.lower()] = (key, value)

    def __delitem__(self, key: str) -> None:
        del self._store[key.lower()]

    def __iter__(self) -> Iterator[str]:
        return (orig_key for orig_key, _ in self._store.values())

    def __len__(self) -> int:
        return len(self._store)


class FakeCosmosHttpError(Exception):
    """Minimal exception carrying `status_code` like `azure.cosmos.exceptions`."""

    def __init__(self, status_code: int, message: str) -> None:
        self.status_code = status_code
        super().__init__(message)


@dataclass
class _FakeClientConnection:
    last_response_headers: CaseInsensitiveMapping = field(
        default_factory=CaseInsensitiveMapping
    )


class FakeCosmosContainer:
    """In-memory Cosmos DB NoSQL container supporting `/pk`, `_etag` 412, and RUs."""

    def __init__(self, *, page_size: int | None = None) -> None:
        self._partitions: dict[str, dict[str, dict[str, Any]]] = {}
        self._page_size = page_size
        self.client_connection = _FakeClientConnection()
        self.queries: list[str] = []
        self.last_match_condition: Any = None

    def upsert_item(
        self,
        body: dict[str, Any],
        *,
        response_hook: Callable[[Mapping[str, Any], Any], None] | None = None,
    ) -> dict[str, Any]:
        doc = copy.deepcopy(body)
        doc["_etag"] = f'"{uuid.uuid4()}"'
        self._partitions.setdefault(doc["pk"], {})[doc["id"]] = doc
        headers = self._set_ru(5.0)
        result = copy.deepcopy(doc)
        if response_hook is not None:
            response_hook(headers, result)
        return result

    def read_item(
        self,
        item: str,
        partition_key: str,
        *,
        response_hook: Callable[[Mapping[str, Any], Any], None] | None = None,
    ) -> dict[str, Any]:
        doc = self._partitions.get(partition_key, {}).get(item)
        if doc is None:
            self._set_ru(1.0)
            raise FakeCosmosHttpError(404, f"Not found: {item}")
        headers = self._set_ru(1.0)
        result = copy.deepcopy(doc)
        if response_hook is not None:
            response_hook(headers, result)
        return result

    def replace_item(
        self,
        item: str,
        body: dict[str, Any],
        *,
        etag: str,
        match_condition: Any,
        response_hook: Callable[[Mapping[str, Any], Any], None] | None = None,
    ) -> dict[str, Any]:
        if match_condition is None:
            raise TypeError("match_condition must not be None")
        self.last_match_condition = match_condition
        pk = body["pk"]
        existing = self._partitions.get(pk, {}).get(item)
        if existing is None:
            self._set_ru(1.0)
            raise FakeCosmosHttpError(404, f"Not found: {item}")
        if existing["_etag"] != etag:
            self._set_ru(1.0)
            raise FakeCosmosHttpError(412, f"Precondition failed on {item}")
        updated = copy.deepcopy(body)
        updated["_etag"] = f'"{uuid.uuid4()}"'
        self._partitions[pk][item] = updated
        headers = self._set_ru(5.5)
        result = copy.deepcopy(updated)
        if response_hook is not None:
            response_hook(headers, result)
        return result

    def delete_item(self, item: str, partition_key: str) -> None:
        partition = self._partitions.get(partition_key)
        if partition is None or item not in partition:
            self._set_ru(1.0)
            raise FakeCosmosHttpError(404, f"Not found: {item}")
        del partition[item]
        if not partition:
            del self._partitions[partition_key]
        self._set_ru(5.0)

    def query_items(
        self,
        query: str,
        parameters: list[dict[str, Any]] | None = None,
        partition_key: str | None = None,
        enable_cross_partition_query: bool | None = None,
        response_hook: Callable[[Mapping[str, Any], Any], None] | None = None,
    ) -> Iterable[dict[str, Any]]:
        self.queries.append(query)
        params = {p["name"]: p["value"] for p in (parameters or ())}
        if partition_key is not None:
            docs = list(self._partitions.get(partition_key, {}).values())
            page_ru = 2.5
        elif enable_cross_partition_query:
            docs = [d for part in self._partitions.values() for d in part.values()]
            page_ru = round(2.5 + 1.2 * len(self._partitions), 2)
        else:
            raise ValueError(
                "partition_key or enable_cross_partition_query=True required"
            )

        matched = [copy.deepcopy(d) for d in docs if _matches_where(d, query, params)]
        if query.strip().startswith("SELECT c.id, c.pk"):
            matched = [{"id": d["id"], "pk": d["pk"]} for d in matched]

        return self._emit_pages(matched, page_ru, response_hook)

    def _emit_pages(
        self,
        items: list[dict[str, Any]],
        page_ru: float,
        response_hook: Callable[[Mapping[str, Any], Any], None] | None,
    ) -> list[dict[str, Any]]:
        if self._page_size is None or len(items) <= self._page_size:
            headers = self._set_ru(page_ru)
            if response_hook is not None:
                response_hook(headers, items)
            return items

        results: list[dict[str, Any]] = []
        for idx in range(0, len(items), self._page_size):
            page = items[idx : idx + self._page_size]
            headers = self._set_ru(page_ru)
            if response_hook is not None:
                response_hook(headers, page)
            results.extend(page)
        return results

    def _set_ru(self, ru: float) -> CaseInsensitiveMapping:
        headers = CaseInsensitiveMapping({"X-MS-Request-Charge": f"{ru:.2f}"})
        self.client_connection.last_response_headers = headers
        return headers


def _matches_where(
    doc: dict[str, Any], query: str, params: dict[str, Any]
) -> bool:
    if " WHERE " not in query:
        return True
    where_part = query.split(" WHERE ", 1)[1].strip()
    for raw_clause in where_part.split(" AND "):
        clause = raw_clause.strip()
        if eq_match := _EQ_CLAUSE.match(clause):
            field_name, param_name = eq_match.groups()
            if doc.get(field_name) != params[param_name]:
                return False
        elif ne_match := _NE_CLAUSE.match(clause):
            field_name, param_name = ne_match.groups()
            if doc.get(field_name) == params[param_name]:
                return False
        elif arr_match := _ARRAY_CONTAINS_CLAUSE.match(clause):
            param_name, field_name = arr_match.groups()
            if doc.get(field_name) not in params[param_name]:
                return False
        else:
            raise ValueError(f"Unsupported fake SQL clause: {clause}")
    return True
