"""Offline ingestion of synthetic plan documents into Supabase pgvector.

Examples, run from ``backend``:

    python -m rag.ingest --plan-code UHC-NAV-GOLD-2026-AZ \
        --file plan_docs/navigate_gold_2026.md
    python -m rag.ingest --all
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

try:
    from dotenv import load_dotenv

    load_dotenv(dotenv_path=Path(__file__).resolve().parents[1] / ".env")
except ImportError:
    pass

from .chunker import DocumentChunk, chunk_markdown
from .config import RagConfig
from .embeddings import EmbeddingProvider, create_embedding_provider
from .models import IngestionResult, PlanRecord


BACKEND_ROOT = Path(__file__).resolve().parents[1]
PLAN_DOCUMENTS: dict[str, str] = {
    "UHC-CHOICE-BRONZE-2026-AZ": "plan_docs/choice_plus_bronze_2026.md",
    "UHC-CHOICE-SILVER-2026-AZ": "plan_docs/choice_plus_silver_2026.md",
    "UHC-NAV-GOLD-2026-AZ": "plan_docs/navigate_gold_2026.md",
}


class IngestionError(RuntimeError):
    """Raised for an invalid document or storage operation."""


def _sha256(value: bytes | str) -> str:
    payload = value if isinstance(value, bytes) else value.encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _header_value(markdown: str, label: str) -> str | None:
    pattern = rf"(?im)^-\s*{re.escape(label)}:\s*(.+?)\s*$"
    match = re.search(pattern, markdown)
    return match.group(1).strip() if match else None


def document_metadata(markdown: str) -> dict[str, str | None]:
    title_match = re.search(r"(?m)^#\s+(.+?)\s*$", markdown)
    return {
        "title": title_match.group(1).strip() if title_match else None,
        "plan_name": _header_value(markdown, "Plan name"),
        "plan_code": _header_value(markdown, "Plan code").strip("`")
        if _header_value(markdown, "Plan code")
        else None,
        "plan_year": _header_value(markdown, "Plan year"),
        "effective_date": _header_value(markdown, "Effective date"),
        "termination_date": _header_value(markdown, "Termination date"),
        "document_version": _header_value(markdown, "Document version"),
    }


def _relative_source_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(BACKEND_ROOT.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def resolve_document_path(value: str | Path) -> Path:
    path = Path(value)
    if path.is_absolute() and path.exists():
        return path
    candidates = [path, BACKEND_ROOT / path]
    for candidate in candidates:
        if candidate.exists() and candidate.is_file():
            return candidate.resolve()
    raise IngestionError(f"Plan document not found: {value}")


def _rows(response: Any) -> list[dict[str, Any]]:
    data = getattr(response, "data", None)
    if data is None and isinstance(response, dict):
        data = response.get("data")
    if isinstance(data, dict):
        return [data]
    return [row for row in (data or []) if isinstance(row, dict)]


class SupabasePlanStore:
    """Small storage adapter so ingestion is testable without Supabase calls."""

    def __init__(self, client: Any):
        self.client = client

    def get_plan(self, plan_code: str) -> PlanRecord:
        try:
            response = (
                self.client.table("plans")
                .select(
                    "plan_id, plan_code, plan_name, plan_year, effective_date, "
                    "termination_date, is_active"
                )
                .eq("plan_code", plan_code)
                .execute()
            )
        except Exception as exc:
            raise IngestionError(
                "Could not load plan identity from Supabase. Apply migrations "
                "005 and 006 before running document ingestion."
            ) from exc
        rows = _rows(response)
        if not rows:
            raise IngestionError(f"No plan found for plan_code={plan_code}.")
        if len(rows) > 1:
            raise IngestionError(f"Multiple plans found for plan_code={plan_code}.")
        plan = PlanRecord.from_row(rows[0])
        if not plan.is_active:
            raise IngestionError(f"Plan {plan_code} is not active.")
        return plan

    def documents_for_plan(self, plan_id: int) -> list[dict[str, Any]]:
        response = (
            self.client.table("plan_documents")
            .select(
                "document_id, plan_id, plan_code, title, document_type, "
                "plan_year, document_version, effective_date, termination_date, "
                "source_path, source_hash, embedding_model, embedding_dimension, "
                "is_active"
            )
            .eq("plan_id", plan_id)
            .execute()
        )
        return _rows(response)

    def chunks_for_document(self, document_id: int) -> list[dict[str, Any]]:
        response = (
            self.client.table("plan_document_chunks")
            .select("chunk_id, chunk_index, content_hash")
            .eq("document_id", document_id)
            .execute()
        )
        return _rows(response)

    def deactivate_active_documents(self, plan_id: int) -> None:
        (
            self.client.table("plan_documents")
            .update({"is_active": False})
            .eq("plan_id", plan_id)
            .eq("is_active", True)
            .execute()
        )

    def activate_document(self, document_id: int, fields: dict[str, Any]) -> None:
        payload = {**fields, "is_active": True}
        (
            self.client.table("plan_documents")
            .update(payload)
            .eq("document_id", document_id)
            .execute()
        )

    def insert_document(self, fields: dict[str, Any]) -> int:
        response = self.client.table("plan_documents").insert(fields).execute()
        rows = _rows(response)
        if not rows or rows[0].get("document_id") is None:
            raise IngestionError("Supabase did not return the inserted document id.")
        return int(rows[0]["document_id"])

    def delete_chunks(self, document_id: int) -> None:
        (
            self.client.table("plan_document_chunks")
            .delete()
            .eq("document_id", document_id)
            .execute()
        )

    def insert_chunks(self, rows: list[dict[str, Any]], batch_size: int = 100) -> None:
        for start in range(0, len(rows), batch_size):
            batch = rows[start : start + batch_size]
            self.client.table("plan_document_chunks").insert(batch).execute()


class PlanDocumentIngestor:
    def __init__(
        self,
        store: SupabasePlanStore,
        embedding_provider: EmbeddingProvider,
        config: RagConfig | None = None,
    ):
        self.store = store
        self.embedding_provider = embedding_provider
        self.config = config or RagConfig.from_env()

    def _validate_metadata(
        self,
        plan: PlanRecord,
        metadata: dict[str, str | None],
    ) -> None:
        if metadata.get("plan_code") != plan.plan_code:
            raise IngestionError(
                f"Document plan_code={metadata.get('plan_code')!r} does not "
                f"match requested plan_code={plan.plan_code!r}."
            )
        if metadata.get("plan_name") and metadata["plan_name"] != plan.plan_name:
            raise IngestionError(
                f"Document plan name={metadata['plan_name']!r} does not match "
                f"database plan name={plan.plan_name!r}."
            )
        if (
            metadata.get("plan_year")
            and plan.plan_year is not None
            and int(metadata["plan_year"]) != plan.plan_year
        ):
            raise IngestionError(
                f"Document plan year={metadata['plan_year']!r} does not match "
                f"database plan year={plan.plan_year!r}."
            )
        if (
            metadata.get("effective_date")
            and plan.effective_date is not None
            and metadata["effective_date"] != plan.effective_date
        ):
            raise IngestionError(
                f"Document effective date={metadata['effective_date']!r} does not "
                f"match database effective date={plan.effective_date!r}."
            )

    def _document_fields(
        self,
        *,
        plan: PlanRecord,
        metadata: dict[str, str | None],
        source_path: str,
        source_hash: str,
    ) -> dict[str, Any]:
        return {
            "plan_id": plan.plan_id,
            "plan_code": plan.plan_code,
            "title": metadata.get("title") or plan.plan_name,
            "document_type": "synthetic_plan_benefit_document",
            "plan_year": plan.plan_year,
            "document_version": metadata.get("document_version") or "unknown",
            "effective_date": plan.effective_date,
            "termination_date": plan.termination_date,
            "source_path": source_path,
            "source_hash": source_hash,
            "embedding_model": self.embedding_provider.model,
            "embedding_dimension": self.embedding_provider.dimension,
            "is_active": True,
        }

    def _chunk_rows(
        self,
        *,
        document_id: int,
        plan: PlanRecord,
        source_hash: str,
        source_path: str,
        metadata: dict[str, str | None],
        chunks: list[DocumentChunk],
        vectors: list[list[float]],
    ) -> list[dict[str, Any]]:
        if len(chunks) != len(vectors):
            raise IngestionError("Embedding count does not match chunk count.")
        rows: list[dict[str, Any]] = []
        for chunk, vector in zip(chunks, vectors):
            content_hash = _sha256(chunk.embedding_text)
            rows.append(
                {
                    "document_id": document_id,
                    "plan_id": plan.plan_id,
                    "plan_code": plan.plan_code,
                    "section_title": chunk.section_title,
                    "subsection_title": chunk.subsection_title,
                    "page_start": None,
                    "page_end": None,
                    "chunk_index": chunk.chunk_index,
                    "content": chunk.content,
                    "embedding_text": chunk.embedding_text,
                    "token_count": chunk.token_count,
                    "metadata": {
                        "source_path": source_path,
                        "source_hash": source_hash,
                        "content_hash": content_hash,
                        "document_version": metadata.get("document_version"),
                        "is_synthetic": True,
                    },
                    "content_hash": content_hash,
                    "embedding": vector,
                }
            )
        return rows

    def ingest_file(self, plan_code: str, file_path: str | Path) -> IngestionResult:
        path = resolve_document_path(file_path)
        raw_bytes = path.read_bytes()
        markdown = raw_bytes.decode("utf-8")
        source_hash = _sha256(raw_bytes)
        source_path = _relative_source_path(path)

        plan = self.store.get_plan(plan_code)
        metadata = document_metadata(markdown)
        self._validate_metadata(plan, metadata)
        chunks = chunk_markdown(
            markdown,
            plan_name=plan.plan_name,
            plan_code=plan.plan_code,
        )
        if not chunks:
            raise IngestionError(f"No content chunks generated from {path}.")

        fields = self._document_fields(
            plan=plan,
            metadata=metadata,
            source_path=source_path,
            source_hash=source_hash,
        )
        existing = self.store.documents_for_plan(plan.plan_id)
        same_hash = next(
            (row for row in existing if row.get("source_hash") == source_hash),
            None,
        )
        if same_hash:
            document_id = int(same_hash["document_id"])
            existing_chunks = self.store.chunks_for_document(document_id)
            expected_hashes = [
                _sha256(chunk.embedding_text) for chunk in chunks
            ]
            existing_hashes = [
                str(row.get("content_hash"))
                for row in sorted(
                    existing_chunks,
                    key=lambda row: int(row.get("chunk_index", 0)),
                )
            ]
            chunks_are_current = existing_hashes == expected_hashes
            embedding_is_current = (
                same_hash.get("embedding_model") == self.embedding_provider.model
                and int(same_hash.get("embedding_dimension") or 0)
                == self.embedding_provider.dimension
            )
            if chunks_are_current and embedding_is_current:
                if not same_hash.get("is_active", False):
                    self.store.deactivate_active_documents(plan.plan_id)
                    self.store.activate_document(document_id, fields)
                return IngestionResult(
                    plan_code=plan.plan_code,
                    document_id=document_id,
                    source_path=source_path,
                    source_hash=source_hash,
                    status="skipped_unchanged",
                    chunks_generated=len(chunks),
                    chunks_written=0,
                    embeddings_requested=0,
                    embedding_model=self.embedding_provider.model,
                    embedding_dimension=self.embedding_provider.dimension,
                )
            document_id_for_repair: int | None = document_id
        else:
            document_id_for_repair = None

        # Embeddings are generated before changing active-version state so a
        # provider failure leaves the previous active document available.
        vectors = self.embedding_provider.embed_documents(
            [chunk.embedding_text for chunk in chunks]
        )

        self.store.deactivate_active_documents(plan.plan_id)
        if document_id_for_repair is None:
            document_id = self.store.insert_document(fields)
        else:
            document_id = document_id_for_repair
            self.store.delete_chunks(document_id)
            self.store.activate_document(document_id, fields)

        rows = self._chunk_rows(
            document_id=document_id,
            plan=plan,
            source_hash=source_hash,
            source_path=source_path,
            metadata=metadata,
            chunks=chunks,
            vectors=vectors,
        )
        self.store.insert_chunks(rows)
        return IngestionResult(
            plan_code=plan.plan_code,
            document_id=document_id,
            source_path=source_path,
            source_hash=source_hash,
            status="ingested",
            chunks_generated=len(chunks),
            chunks_written=len(rows),
            embeddings_requested=len(chunks),
            embedding_model=self.embedding_provider.model,
            embedding_dimension=self.embedding_provider.dimension,
        )


def create_supabase_store() -> SupabasePlanStore:
    try:
        from supabase import create_client
    except ImportError as exc:
        raise IngestionError("Supabase ingestion requires the supabase package.") from exc
    url = os.environ.get("SUPABASE_URL")
    key = os.environ.get("SUPABASE_KEY")
    if not url or not key:
        raise IngestionError("Set SUPABASE_URL and SUPABASE_KEY before ingestion.")
    return SupabasePlanStore(create_client(url, key))


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Ingest plan documents into Supabase pgvector.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--all", action="store_true", help="Ingest all supported demo plans.")
    group.add_argument("--plan-code", help="Stable plan code for one document.")
    parser.add_argument("--file", help="Markdown document path for --plan-code.")
    return parser


def run_ingestion(
    *,
    plan_code: str | None = None,
    file_path: str | Path | None = None,
    ingest_all: bool = False,
    store: SupabasePlanStore | None = None,
    embedding_provider: EmbeddingProvider | None = None,
    config: RagConfig | None = None,
) -> list[IngestionResult]:
    if ingest_all and (plan_code or file_path):
        raise IngestionError("--all cannot be combined with --plan-code or --file.")
    if not ingest_all and (not plan_code or not file_path):
        raise IngestionError("A plan_code and file_path are required unless --all is used.")

    config = config or RagConfig.from_env()
    store = store or create_supabase_store()
    embedding_provider = embedding_provider or create_embedding_provider(config)
    ingestor = PlanDocumentIngestor(store, embedding_provider, config)

    targets = (
        list(PLAN_DOCUMENTS.items())
        if ingest_all
        else [(str(plan_code), str(file_path))]
    )
    return [ingestor.ingest_file(code, path) for code, path in targets]


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        results = run_ingestion(
            plan_code=args.plan_code,
            file_path=args.file,
            ingest_all=args.all,
        )
    except (IngestionError, ValueError) as exc:
        print(f"Ingestion failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps([result.as_dict() for result in results], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
