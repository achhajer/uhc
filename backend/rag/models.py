"""Data models shared by the plan-scoped RAG pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class PlanRecord:
    plan_id: int
    plan_code: str
    plan_name: str
    plan_year: int | None
    effective_date: str | None
    termination_date: str | None
    is_active: bool

    @classmethod
    def from_row(cls, row: dict[str, Any]) -> "PlanRecord":
        required = ("plan_id", "plan_code", "plan_name")
        missing = [field for field in required if row.get(field) is None]
        if missing:
            raise ValueError(
                "Plan row is missing required identity fields: "
                + ", ".join(missing)
            )
        return cls(
            plan_id=int(row["plan_id"]),
            plan_code=str(row["plan_code"]),
            plan_name=str(row["plan_name"]),
            plan_year=(
                int(row["plan_year"]) if row.get("plan_year") is not None else None
            ),
            effective_date=(
                str(row["effective_date"])
                if row.get("effective_date") is not None
                else None
            ),
            termination_date=(
                str(row["termination_date"])
                if row.get("termination_date") is not None
                else None
            ),
            is_active=bool(row.get("is_active", True)),
        )

    def as_dict(self) -> dict[str, Any]:
        """Return plan identity without exposing member-specific data."""
        return asdict(self)


@dataclass(frozen=True)
class IngestionResult:
    plan_code: str
    document_id: int | None
    source_path: str
    source_hash: str
    status: str
    chunks_generated: int
    chunks_written: int
    embeddings_requested: int
    embedding_model: str
    embedding_dimension: int

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RetrievedChunk:
    """One plan-filtered chunk returned by hybrid retrieval."""

    chunk_id: int
    document_id: int
    plan_id: int
    plan_code: str
    section_title: str | None
    subsection_title: str | None
    page_start: int | None
    page_end: int | None
    chunk_index: int
    content: str
    embedding_text: str | None
    token_count: int | None
    metadata: dict[str, Any]
    content_hash: str | None
    semantic_score: float
    keyword_score: float
    fused_score: float
    semantic_rank: int | None
    keyword_rank: int | None
    confidence: float


@dataclass(frozen=True)
class RagResult:
    """Bounded retrieval output suitable for a later agent turn."""

    session_id: str
    query: str
    resolved_plan: dict[str, Any]
    chunks: list[RetrievedChunk]
    sections: list[dict[str, Any]]
    context_text: str
    confidence: float
    candidate_count: int
    timings_ms: dict[str, float]

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)
