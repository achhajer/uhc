"""Authenticated, plan-scoped hybrid retrieval for plan knowledge.

The retriever deliberately has no LangGraph or LLM dependency.  It resolves a
plan from the authenticated database session, embeds the user's query once,
uses the database RPC for filtered vector + full-text search, and returns a
small bounded context suitable for a later agent phase.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from datetime import date
from typing import Any, Callable, Iterable, Mapping

from .chunker import estimate_token_count
from .config import RagConfig
from .embeddings import EmbeddingProvider, create_embedding_provider
from .models import PlanRecord, RagResult, RetrievedChunk
from logger import log_latency_event


_QUERY_EMBEDDING_CACHE_MAX = 512
_query_embedding_cache: OrderedDict[
    tuple[str, str, int, str], tuple[float, ...]
] = OrderedDict()
_query_embedding_cache_lock = threading.Lock()


def clear_query_embedding_cache_for_tests() -> None:
    """Clear the process-local query cache for deterministic test isolation."""
    with _query_embedding_cache_lock:
        _query_embedding_cache.clear()


def _normalized_query_for_cache(query: str) -> str:
    return " ".join(query.split()).casefold()


def _cached_query_embedding(
    key: tuple[str, str, int, str],
) -> list[float] | None:
    with _query_embedding_cache_lock:
        vector = _query_embedding_cache.pop(key, None)
        if vector is None:
            return None
        _query_embedding_cache[key] = vector
    return list(vector)


def _store_query_embedding(
    key: tuple[str, str, int, str],
    vector: list[float],
    max_size: int,
) -> None:
    if max_size < 1:
        return
    with _query_embedding_cache_lock:
        _query_embedding_cache.pop(key, None)
        _query_embedding_cache[key] = tuple(vector)
        while len(_query_embedding_cache) > min(max_size, _QUERY_EMBEDDING_CACHE_MAX):
            _query_embedding_cache.popitem(last=False)


class RagError(RuntimeError):
    """Base error for the retrieval subsystem."""


class RagDisabledError(RagError):
    """Raised when RAG has been disabled by configuration."""


class RagAuthError(RagError):
    """Raised when a session is missing or is not authenticated."""


class RagStorageError(RagError):
    """Raised when the RAG schema or search RPC is unavailable."""


class RagRetrievalError(RagError):
    """Raised when query embedding or retrieval cannot complete safely."""


class PlanIsolationError(RagRetrievalError):
    """Raised when a storage result violates the resolved plan boundary."""


@dataclass(frozen=True)
class AuthenticatedPlanSession:
    """The only identity allowed to scope a retrieval request."""

    db_session_id: int
    member_id: int
    plan: PlanRecord


def _rows(response: Any) -> list[dict[str, Any]]:
    data = getattr(response, "data", None)
    if data is None and isinstance(response, Mapping):
        data = response.get("data")
    if isinstance(data, Mapping):
        return [dict(data)]
    return [dict(row) for row in (data or []) if isinstance(row, Mapping)]


def _number(value: Any, default: float = 0.0) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return parsed if math.isfinite(parsed) else default


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _is_true(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return value is True or value == 1


def _parse_iso_date(value: str | None) -> date | None:
    if not value:
        return None
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError as exc:
        raise RagStorageError(f"Invalid plan date value: {value!r}") from exc


def _row_key(row: Mapping[str, Any], fallback: int) -> tuple[str, str]:
    if row.get("chunk_id") is not None:
        return ("chunk", str(row["chunk_id"]))
    if row.get("content_hash"):
        return ("hash", str(row["content_hash"]))
    return ("row", str(fallback))


def reciprocal_rank_fusion(
    semantic_rows: Iterable[Mapping[str, Any]],
    keyword_rows: Iterable[Mapping[str, Any]],
    *,
    semantic_weight: float = 0.70,
    keyword_weight: float = 0.30,
    rrf_k: int = 60,
) -> list[dict[str, Any]]:
    """Fuse two ranked result sets deterministically with weighted RRF.

    The production path performs this fusion inside the Supabase RPC to keep
    retrieval to one database round trip.  Keeping the same calculation here
    gives tests and future adapters a provider-neutral deterministic fallback.
    """
    if rrf_k < 1:
        raise ValueError("rrf_k must be positive")
    if semantic_weight < 0 or keyword_weight < 0:
        raise ValueError("rank-fusion weights cannot be negative")

    merged: dict[tuple[str, str], dict[str, Any]] = {}
    for branch, rows, weight in (
        ("semantic", semantic_rows, semantic_weight),
        ("keyword", keyword_rows, keyword_weight),
    ):
        for rank, source_row in enumerate(rows, start=1):
            row = dict(source_row)
            key = _row_key(row, rank)
            target = merged.setdefault(key, row)
            for field, value in row.items():
                if target.get(field) is None and value is not None:
                    target[field] = value
            target[f"{branch}_rank"] = rank
            target[f"{branch}_score"] = _number(
                row.get(f"{branch}_score"),
                _number(row.get("score")),
            )
            target["fused_score"] = _number(target.get("fused_score")) + (
                weight / (rrf_k + rank)
            )

    return sorted(
        merged.values(),
        key=lambda row: (
            -_number(row.get("fused_score")),
            str(row.get("chunk_id") or row.get("content_hash") or ""),
        ),
    )


def _vector_literal(vector: list[float], dimension: int) -> str:
    if len(vector) != dimension:
        raise RagRetrievalError(
            f"Query embedding dimension {len(vector)} does not match "
            f"configured dimension {dimension}."
        )
    values: list[str] = []
    for value in vector:
        number = _number(value, default=math.nan)
        if not math.isfinite(number):
            raise RagRetrievalError("Query embedding contains a non-finite value.")
        values.append(f"{number:.10g}")
    return "[" + ",".join(values) + "]"


class SupabaseSessionResolver:
    """Resolve an API session string to its authenticated member plan."""

    def __init__(
        self,
        client: Any,
        *,
        session_pk_resolver: Callable[[str], int | None] | None = None,
        today_fn: Callable[[], date] = date.today,
    ):
        self.client = client
        self.session_pk_resolver = session_pk_resolver
        self.today_fn = today_fn

    def _database_session_id(self, session_id: str) -> int:
        if not isinstance(session_id, str) or not session_id.strip():
            raise RagAuthError("An authenticated session_id is required.")

        # In the live API, only main.py's server-side map may translate the
        # client string into a database session.  Numeric IDs are accepted
        # only for direct library use and deterministic tests where no map is
        # supplied; this prevents a caller from guessing a DB primary key at
        # the debug endpoint.
        if self.session_pk_resolver is not None:
            try:
                resolved = self.session_pk_resolver(session_id)
            except Exception as exc:
                raise RagAuthError("The session could not be resolved.") from exc
            if resolved is None:
                raise RagAuthError("Session not found or not authenticated.")
            try:
                return int(resolved)
            except (TypeError, ValueError) as exc:
                raise RagAuthError("The session could not be resolved.") from exc

        if session_id.isdigit():
            return int(session_id)
        raise RagAuthError("Session not found or not authenticated.")

    def resolve(self, session_id: str) -> AuthenticatedPlanSession:
        db_session_id = self._database_session_id(session_id)
        try:
            session_response = (
                self.client.table("conversation_sessions")
                .select("session_id, member_id, authenticated")
                .eq("session_id", db_session_id)
                .execute()
            )
        except Exception as exc:
            raise RagStorageError(
                "Could not read the authenticated conversation session."
            ) from exc

        session_rows = _rows(session_response)
        if not session_rows:
            raise RagAuthError("Session not found or not authenticated.")
        session_row = session_rows[0]
        if not _is_true(session_row.get("authenticated")):
            raise RagAuthError("Session not found or not authenticated.")
        try:
            member_id = int(session_row["member_id"])
        except (KeyError, TypeError, ValueError) as exc:
            raise RagAuthError("Session is authenticated without a member.") from exc

        try:
            member_response = (
                self.client.table("members")
                .select("member_id, plan_id")
                .eq("member_id", member_id)
                .execute()
            )
            member_rows = _rows(member_response)
            if not member_rows:
                raise RagAuthError("The authenticated member was not found.")
            plan_id = int(member_rows[0]["plan_id"])
            plan_response = (
                self.client.table("plans")
                .select(
                    "plan_id, plan_code, plan_name, plan_year, effective_date, "
                    "termination_date, is_active"
                )
                .eq("plan_id", plan_id)
                .execute()
            )
        except RagAuthError:
            raise
        except Exception as exc:
            raise RagStorageError(
                "Could not resolve the authenticated member's plan identity. "
                "Apply migration 005 before using plan-scoped retrieval."
            ) from exc

        plan_rows = _rows(plan_response)
        if not plan_rows:
            raise RagAuthError("The authenticated member's plan was not found.")
        try:
            plan = PlanRecord.from_row(plan_rows[0])
        except (TypeError, ValueError) as exc:
            raise RagStorageError("The member plan has incomplete identity fields.") from exc

        today = self.today_fn()
        effective_date = _parse_iso_date(plan.effective_date)
        termination_date = _parse_iso_date(plan.termination_date)
        if (
            not plan.is_active
            or (effective_date is not None and effective_date > today)
            or (termination_date is not None and termination_date < today)
        ):
            raise RagAuthError("The authenticated member does not have an active plan.")

        return AuthenticatedPlanSession(
            db_session_id=db_session_id,
            member_id=member_id,
            plan=plan,
        )


class SupabaseHybridSearch:
    """One-call database adapter for hard-filtered hybrid search."""

    RPC_NAME = "hybrid_search_plan_chunks"

    def __init__(self, client: Any, config: RagConfig):
        self.client = client
        self.config = config

    def search(
        self,
        *,
        plan_id: int,
        query_text: str,
        query_embedding: list[float],
        match_count: int,
    ) -> list[dict[str, Any]]:
        params = {
            "filter_plan_id": int(plan_id),
            "query_text": query_text,
            "query_embedding": _vector_literal(
                query_embedding,
                self.config.embedding_dimension,
            ),
            "match_count": int(match_count),
            "semantic_weight": (
                self.config.semantic_weight
                if self.config.enable_hybrid_search
                else 1.0
            ),
            "keyword_weight": (
                self.config.keyword_weight
                if self.config.enable_hybrid_search
                else 0.0
            ),
        }
        try:
            response = self.client.rpc(self.RPC_NAME, params).execute()
        except Exception as exc:
            raise RagStorageError(
                "Hybrid plan retrieval is unavailable. Apply migrations 006 "
                "and 007 before using RAG retrieval."
            ) from exc
        return _rows(response)


def _metadata(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return {}
        return dict(parsed) if isinstance(parsed, Mapping) else {}
    return {}


def _content_key(row: Mapping[str, Any]) -> str:
    content_hash = row.get("content_hash")
    if content_hash:
        return "hash:" + str(content_hash)
    normalized = re.sub(r"\s+", " ", str(row.get("content") or "").strip()).lower()
    return "content:" + hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _chunk_confidence(
    *,
    semantic_score: float,
    keyword_score: float,
    semantic_rank: int | None,
    keyword_rank: int | None,
) -> float:
    semantic = _clamp(semantic_score)
    keyword = _clamp(keyword_score / (1.0 + max(keyword_score, 0.0)))
    score = 0.70 * semantic + 0.30 * keyword
    if score == 0.0:
        ranks = [rank for rank in (semantic_rank, keyword_rank) if rank is not None]
        score = 0.35 / (min(ranks) if ranks else 1)
    return round(_clamp(score), 4)


def _truncate_to_token_budget(text: str, token_budget: int) -> str:
    if token_budget <= 0:
        return ""
    if estimate_token_count(text) <= token_budget:
        return text
    words = text.split()
    low, high = 0, len(words)
    best = ""
    while low <= high:
        middle = (low + high) // 2
        candidate = " ".join(words[:middle]).rstrip()
        if estimate_token_count(candidate) <= token_budget:
            best = candidate
            low = middle + 1
        else:
            high = middle - 1
    if not best:
        return ""
    with_ellipsis = best + " …"
    return with_ellipsis if estimate_token_count(with_ellipsis) <= token_budget else best


class PlanScopedRetriever:
    """Resolve, retrieve, isolate, deduplicate, and budget plan context."""

    def __init__(
        self,
        *,
        client: Any,
        embedding_provider: EmbeddingProvider,
        config: RagConfig | None = None,
        session_pk_resolver: Callable[[str], int | None] | None = None,
        today_fn: Callable[[], date] = date.today,
    ):
        self.config = config or RagConfig.from_env()
        self.session_resolver = SupabaseSessionResolver(
            client,
            session_pk_resolver=session_pk_resolver,
            today_fn=today_fn,
        )
        self.embedding_provider = embedding_provider
        self.search = SupabaseHybridSearch(client, self.config)

    def _rank_and_dedupe(
        self,
        rows: list[dict[str, Any]],
        plan: PlanRecord,
    ) -> list[RetrievedChunk]:
        seen_chunk_ids: set[str] = set()
        seen_content: set[str] = set()
        output: list[RetrievedChunk] = []

        for row in rows:
            try:
                row_plan_id = int(row["plan_id"])
            except (KeyError, TypeError, ValueError) as exc:
                raise RagStorageError("A retrieval result is missing plan_id.") from exc
            if row_plan_id != plan.plan_id:
                raise PlanIsolationError(
                    "Hybrid retrieval returned a chunk outside the authenticated plan."
                )
            row_plan_code = row.get("plan_code")
            if row_plan_code is not None and str(row_plan_code) != plan.plan_code:
                raise PlanIsolationError(
                    "Hybrid retrieval returned a chunk with the wrong plan code."
                )
            if row.get("document_is_active") is False:
                continue
            content = str(row.get("content") or "").strip()
            if not content:
                continue

            chunk_id = str(row.get("chunk_id") or "")
            content_key = _content_key(row)
            if (chunk_id and chunk_id in seen_chunk_ids) or content_key in seen_content:
                continue
            if chunk_id:
                seen_chunk_ids.add(chunk_id)
            seen_content.add(content_key)

            semantic_score = _number(row.get("semantic_score"))
            keyword_score = _number(row.get("keyword_score"))
            fused_score = _number(row.get("fused_score"))
            semantic_rank = (
                int(row["semantic_rank"])
                if row.get("semantic_rank") is not None
                else None
            )
            keyword_rank = (
                int(row["keyword_rank"])
                if row.get("keyword_rank") is not None
                else None
            )
            if fused_score == 0.0:
                fused_score = (
                    self.config.semantic_weight / (60 + semantic_rank)
                    if semantic_rank
                    else 0.0
                ) + (
                    self.config.keyword_weight / (60 + keyword_rank)
                    if keyword_rank
                    else 0.0
                )
            output.append(
                RetrievedChunk(
                    chunk_id=int(row["chunk_id"]),
                    document_id=int(row["document_id"]),
                    plan_id=row_plan_id,
                    plan_code=plan.plan_code,
                    section_title=(
                        str(row["section_title"])
                        if row.get("section_title") is not None
                        else None
                    ),
                    subsection_title=(
                        str(row["subsection_title"])
                        if row.get("subsection_title") is not None
                        else None
                    ),
                    page_start=(
                        int(row["page_start"])
                        if row.get("page_start") is not None
                        else None
                    ),
                    page_end=(
                        int(row["page_end"])
                        if row.get("page_end") is not None
                        else None
                    ),
                    chunk_index=int(row.get("chunk_index", 0)),
                    content=content,
                    embedding_text=(
                        str(row["embedding_text"])
                        if row.get("embedding_text") is not None
                        else None
                    ),
                    token_count=(
                        int(row["token_count"])
                        if row.get("token_count") is not None
                        else estimate_token_count(content)
                    ),
                    metadata=_metadata(row.get("metadata")),
                    content_hash=(
                        str(row["content_hash"])
                        if row.get("content_hash") is not None
                        else None
                    ),
                    semantic_score=semantic_score,
                    keyword_score=keyword_score,
                    fused_score=fused_score,
                    semantic_rank=semantic_rank,
                    keyword_rank=keyword_rank,
                    confidence=_chunk_confidence(
                        semantic_score=semantic_score,
                        keyword_score=keyword_score,
                        semantic_rank=semantic_rank,
                        keyword_rank=keyword_rank,
                    ),
                )
            )

        return sorted(
            output,
            key=lambda chunk: (-chunk.fused_score, chunk.chunk_id),
        )

    @staticmethod
    def _context_block(index: int, chunk: RetrievedChunk) -> str:
        section = chunk.section_title or "Plan document"
        if chunk.subsection_title:
            section += f" / {chunk.subsection_title}"
        return (
            f"[SOURCE {index}]\n"
            f"Plan: {chunk.plan_code}\n"
            f"Section: {section}\n"
            f"{chunk.content}"
        )

    def _budget_context(
        self,
        chunks: list[RetrievedChunk],
    ) -> tuple[list[RetrievedChunk], str, list[dict[str, Any]]]:
        selected: list[RetrievedChunk] = []
        blocks: list[str] = []
        used_tokens = 0
        budget = self.config.max_context_tokens

        for chunk in chunks:
            block = self._context_block(len(selected) + 1, chunk)
            block_tokens = estimate_token_count(block)
            if block_tokens <= budget - used_tokens:
                selected.append(chunk)
                blocks.append(block)
                used_tokens += block_tokens
                continue
            if not selected and budget > 0:
                truncated = _truncate_to_token_budget(block, budget)
                if truncated:
                    selected.append(chunk)
                    blocks.append(truncated)
                break

        sections: list[dict[str, Any]] = []
        section_indexes: dict[tuple[str | None, str | None], int] = {}
        for chunk in selected:
            key = (chunk.section_title, chunk.subsection_title)
            if key in section_indexes:
                sections[section_indexes[key]]["chunk_ids"].append(chunk.chunk_id)
                continue
            section_indexes[key] = len(sections)
            sections.append(
                {
                    "section_title": chunk.section_title,
                    "subsection_title": chunk.subsection_title,
                    "chunk_ids": [chunk.chunk_id],
                    "document_id": chunk.document_id,
                }
            )
        return selected, "\n\n".join(blocks), sections

    def retrieve(
        self,
        *,
        session_id: str,
        query: str,
        top_k: int | None = None,
    ) -> RagResult:
        if not self.config.enabled:
            raise RagDisabledError("RAG retrieval is disabled.")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must not be empty")
        if top_k is not None and (top_k < 1 or top_k > 50):
            raise ValueError("top_k must be between 1 and 50")

        started = time.perf_counter()
        resolved_started = time.perf_counter()
        resolved = self.session_resolver.resolve(session_id)
        resolved_ms = (time.perf_counter() - resolved_started) * 1000.0

        embedding_started = time.perf_counter()
        cache_key = (
            str(self.config.embedding_provider).strip().lower(),
            str(getattr(self.embedding_provider, "model", self.config.embedding_model)),
            int(getattr(self.embedding_provider, "dimension", self.config.embedding_dimension)),
            _normalized_query_for_cache(query),
        )
        cached_embedding = _cached_query_embedding(cache_key)
        embedding_cache_hit = cached_embedding is not None
        log_latency_event(
            "embedding_start",
            session_id=session_id,
            plan_id=resolved.plan.plan_id,
            cache_hit=embedding_cache_hit,
        )
        if cached_embedding is not None:
            query_embedding = cached_embedding
        else:
            try:
                query_embedding = self.embedding_provider.embed_query(query.strip())
            except Exception as exc:
                log_latency_event(
                    "embedding_end",
                    session_id=session_id,
                    plan_id=resolved.plan.plan_id,
                    duration_ms=(time.perf_counter() - embedding_started) * 1000.0,
                    status="error",
                    cache_hit=False,
                )
                if isinstance(exc, RagRetrievalError):
                    raise
                raise RagRetrievalError("Could not embed the retrieval query.") from exc
            _store_query_embedding(
                cache_key,
                query_embedding,
                self.config.query_embedding_cache_size,
            )
        embedding_ms = (time.perf_counter() - embedding_started) * 1000.0
        log_latency_event(
            "embedding_end",
            session_id=session_id,
            plan_id=resolved.plan.plan_id,
            duration_ms=embedding_ms,
            status="success",
            cache_hit=embedding_cache_hit,
        )

        requested_top_k = top_k if top_k is not None else self.config.final_chunks
        final_limit = min(requested_top_k, self.config.final_chunks)
        match_count = max(self.config.top_k, final_limit)

        search_started = time.perf_counter()
        log_latency_event(
            "retrieval_start",
            session_id=session_id,
            plan_id=resolved.plan.plan_id,
        )
        try:
            raw_rows = self.search.search(
                plan_id=resolved.plan.plan_id,
                query_text=query.strip(),
                query_embedding=query_embedding,
                match_count=match_count,
            )
        except Exception:
            log_latency_event(
                "retrieval_end",
                session_id=session_id,
                plan_id=resolved.plan.plan_id,
                duration_ms=(time.perf_counter() - search_started) * 1000.0,
                status="error",
            )
            raise
        search_ms = (time.perf_counter() - search_started) * 1000.0
        log_latency_event(
            "retrieval_end",
            session_id=session_id,
            plan_id=resolved.plan.plan_id,
            duration_ms=search_ms,
            status="success",
            result_count=len(raw_rows),
        )

        postprocess_started = time.perf_counter()
        ranked_chunks = self._rank_and_dedupe(raw_rows, resolved.plan)
        candidate_count = len(ranked_chunks)
        final_chunks, context_text, sections = self._budget_context(
            ranked_chunks[:final_limit]
        )
        if final_chunks:
            confidence = round(
                _clamp(
                    0.75 * final_chunks[0].confidence
                    + 0.25
                    * sum(chunk.confidence for chunk in final_chunks)
                    / len(final_chunks)
                ),
                4,
            )
        else:
            confidence = 0.0
        postprocess_ms = (time.perf_counter() - postprocess_started) * 1000.0
        total_ms = (time.perf_counter() - started) * 1000.0

        return RagResult(
            session_id=session_id,
            query=query.strip(),
            resolved_plan=resolved.plan.as_dict(),
            chunks=final_chunks,
            sections=sections,
            context_text=context_text,
            confidence=confidence,
            candidate_count=candidate_count,
            timings_ms={
                "resolve_ms": round(resolved_ms, 2),
                "embedding_ms": round(embedding_ms, 2),
                "embedding_cache_hit": 1.0 if embedding_cache_hit else 0.0,
                "search_ms": round(search_ms, 2),
                "postprocess_ms": round(postprocess_ms, 2),
                "total_ms": round(total_ms, 2),
                "budget_ms": float(self.config.total_budget_ms),
            },
        )


def retrieve_plan_context(
    *,
    session_id: str,
    query: str,
    top_k: int | None = None,
    supabase_client: Any | None = None,
    embedding_provider: EmbeddingProvider | None = None,
    config: RagConfig | None = None,
    session_pk_resolver: Callable[[str], int | None] | None = None,
    retriever: PlanScopedRetriever | None = None,
) -> RagResult:
    """Retrieve plan context using only the authenticated session identity."""
    if retriever is not None:
        return retriever.retrieve(session_id=session_id, query=query, top_k=top_k)

    runtime_config = config or RagConfig.from_env()
    client = supabase_client
    if client is None:
        try:
            from supabase import create_client

            client = create_client(
                os.environ["SUPABASE_URL"],
                os.environ["SUPABASE_KEY"],
            )
        except Exception as exc:
            raise RagStorageError("Supabase is not configured for RAG retrieval.") from exc
    if embedding_provider is not None:
        provider = embedding_provider
    else:
        try:
            provider = create_embedding_provider(runtime_config)
        except Exception as exc:
            raise RagRetrievalError(
                "The configured RAG embedding provider is unavailable."
            ) from exc
    return PlanScopedRetriever(
        client=client,
        embedding_provider=provider,
        config=runtime_config,
        session_pk_resolver=session_pk_resolver,
    ).retrieve(session_id=session_id, query=query, top_k=top_k)


__all__ = [
    "AuthenticatedPlanSession",
    "PlanIsolationError",
    "PlanScopedRetriever",
    "RagAuthError",
    "RagDisabledError",
    "RagError",
    "RagRetrievalError",
    "RagStorageError",
    "SupabaseHybridSearch",
    "SupabaseSessionResolver",
    "reciprocal_rank_fusion",
    "retrieve_plan_context",
]
