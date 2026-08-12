"""Phase 4 idempotent ingestion tests using an in-memory Supabase double."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag.config import RagConfig  # noqa: E402
from rag.embeddings import EmbeddingProvider  # noqa: E402
from rag.ingest import (  # noqa: E402
    IngestionError,
    PlanDocumentIngestor,
    SupabasePlanStore,
)


class Response:
    def __init__(self, data):
        self.data = data


class Query:
    def __init__(self, database, table):
        self.database = database
        self.table_name = table
        self.operation = "select"
        self.payload = None
        self.filters: list[tuple[str, object]] = []

    def select(self, _fields):
        self.operation = "select"
        return self

    def insert(self, payload):
        self.operation = "insert"
        self.payload = payload
        return self

    def update(self, payload):
        self.operation = "update"
        self.payload = payload
        return self

    def delete(self):
        self.operation = "delete"
        return self

    def eq(self, field, value):
        self.filters.append((field, value))
        return self

    def _matches(self, row):
        return all(row.get(field) == value for field, value in self.filters)

    def execute(self):
        rows = self.database.tables.setdefault(self.table_name, [])
        if self.operation == "select":
            return Response([dict(row) for row in rows if self._matches(row)])
        if self.operation == "insert":
            payload_rows = self.payload if isinstance(self.payload, list) else [self.payload]
            inserted = []
            for payload in payload_rows:
                row = dict(payload)
                key = "document_id" if self.table_name == "plan_documents" else "chunk_id"
                row[key] = self.database.next_id(self.table_name)
                rows.append(row)
                inserted.append(dict(row))
            return Response(inserted)
        if self.operation == "update":
            updated = []
            for row in rows:
                if self._matches(row):
                    row.update(self.payload)
                    updated.append(dict(row))
            return Response(updated)
        if self.operation == "delete":
            kept = [row for row in rows if not self._matches(row)]
            deleted = [row for row in rows if self._matches(row)]
            self.database.tables[self.table_name] = kept
            return Response(deleted)
        raise AssertionError(f"unsupported operation {self.operation}")


class Database:
    def __init__(self):
        self.tables = {
            "plans": [
                {
                    "plan_id": 3,
                    "plan_code": "UHC-NAV-GOLD-2026-AZ",
                    "plan_name": "UHC Navigate Gold",
                    "plan_year": 2026,
                    "effective_date": "2026-01-01",
                    "termination_date": None,
                    "is_active": True,
                }
            ],
            "plan_documents": [],
            "plan_document_chunks": [],
        }
        self.counters = {"plan_documents": 100, "plan_document_chunks": 1000}

    def table(self, table_name):
        return Query(self, table_name)

    def next_id(self, table_name):
        self.counters[table_name] += 1
        return self.counters[table_name]


class FakeEmbeddingProvider(EmbeddingProvider):
    model = "fake-embedding"
    dimension = 3

    def __init__(self):
        self.calls: list[list[str]] = []

    def embed_query(self, text):
        return [1.0, 0.0, 0.0]

    def embed_documents(self, texts):
        self.calls.append(list(texts))
        return [[float(index), 1.0, 2.0] for index, _ in enumerate(texts)]


DOCUMENT = """# UHC Navigate Gold 2026

> **Synthetic/demo plan document.** no member information.

## Document Metadata

- Plan name: UHC Navigate Gold
- Plan code: `UHC-NAV-GOLD-2026-AZ`
- Plan year: 2026
- Effective date: 2026-01-01
- Document version: 2026.1-demo

## Physical Therapy

The demonstration limit is 30 visits per calendar year.
"""


def _ingestor(database, provider):
    return PlanDocumentIngestor(
        SupabasePlanStore(database),
        provider,
        RagConfig(embedding_model=provider.model, embedding_dimension=provider.dimension),
    )


def test_ingestion_is_idempotent_and_does_not_reembed_unchanged_documents():
    database = Database()
    provider = FakeEmbeddingProvider()
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "navigate_gold_2026.md"
        path.write_text(DOCUMENT, encoding="utf-8")
        ingestor = _ingestor(database, provider)

        first = ingestor.ingest_file("UHC-NAV-GOLD-2026-AZ", path)
        second = ingestor.ingest_file("UHC-NAV-GOLD-2026-AZ", path)

    assert first.status == "ingested"
    assert second.status == "skipped_unchanged"
    assert first.chunks_written == 3
    assert second.embeddings_requested == 0
    assert len(provider.calls) == 1
    assert len(database.tables["plan_documents"]) == 1
    assert len(database.tables["plan_document_chunks"]) == first.chunks_written


def test_changed_source_creates_one_new_active_version():
    database = Database()
    provider = FakeEmbeddingProvider()
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "navigate_gold_2026.md"
        path.write_text(DOCUMENT, encoding="utf-8")
        ingestor = _ingestor(database, provider)
        first = ingestor.ingest_file("UHC-NAV-GOLD-2026-AZ", path)
        path.write_text(DOCUMENT.replace("30 visits", "31 visits"), encoding="utf-8")
        second = ingestor.ingest_file("UHC-NAV-GOLD-2026-AZ", path)

    assert first.document_id != second.document_id
    assert len(provider.calls) == 2
    assert len(database.tables["plan_documents"]) == 2
    assert sum(bool(row["is_active"]) for row in database.tables["plan_documents"]) == 1
    assert second.status == "ingested"


def test_document_plan_identity_must_match_requested_plan():
    database = Database()
    provider = FakeEmbeddingProvider()
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "wrong.md"
        path.write_text(DOCUMENT.replace("UHC-NAV-GOLD-2026-AZ", "WRONG-PLAN"), encoding="utf-8")
        try:
            _ingestor(database, provider).ingest_file("UHC-NAV-GOLD-2026-AZ", path)
        except IngestionError as exc:
            assert "does not match requested plan_code" in str(exc)
        else:
            raise AssertionError("mismatched document identity was accepted")


def run_all() -> int:
    tests = [
        test_ingestion_is_idempotent_and_does_not_reembed_unchanged_documents,
        test_changed_source_creates_one_new_active_version,
        test_document_plan_identity_must_match_requested_plan,
    ]
    failures = 0
    for test in tests:
        try:
            test()
        except AssertionError as exc:
            failures += 1
            print(f"[FAIL] {test.__name__}: {exc}")
        else:
            print(f"[PASS] {test.__name__}")
    print(f"{len(tests) - failures} passed | {failures} failed | {len(tests)} total")
    return failures


if __name__ == "__main__":
    raise SystemExit(run_all())
