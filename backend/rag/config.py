"""Central configuration for the plan-scoped RAG subsystem."""

from __future__ import annotations

import os
from dataclasses import dataclass


def _load_backend_dotenv() -> None:
    try:
        from dotenv import load_dotenv

        from pathlib import Path

        backend_root = Path(__file__).resolve().parents[1]
        load_dotenv(dotenv_path=backend_root / ".env")
    except ImportError:
        pass


_load_backend_dotenv()


def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int, minimum: int = 1) -> int:
    value = os.environ.get(name)
    if value is None or not value.strip():
        return default
    try:
        parsed = int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if parsed < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return parsed


def _env_float(
    name: str,
    default: float,
    minimum: float = 0.0,
    maximum: float = 1.0,
) -> float:
    value = os.environ.get(name)
    if value is None or not value.strip():
        return default
    try:
        parsed = float(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number") from exc
    if parsed < minimum or parsed > maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}")
    return parsed


@dataclass(frozen=True)
class RagConfig:
    """Runtime settings shared by ingestion and standalone retrieval."""

    enabled: bool = True
    embedding_provider: str = "gemini"
    embedding_model: str = "gemini-embedding-2"
    embedding_dimension: int = 768
    embedding_batch_size: int = 16
    embedding_timeout_ms: int = 60_000
    query_embedding_cache_size: int = 512
    # A short-lived server-side identity cache removes repeated session ->
    # member -> plan reads while retaining a bounded revalidation window.
    identity_cache_ttl_ms: int = 300_000
    top_k: int = 6
    final_chunks: int = 4
    max_context_tokens: int = 1_800
    enable_hybrid_search: bool = True
    enable_reranker: bool = False
    enable_query_rewrite: bool = False
    semantic_weight: float = 0.70
    keyword_weight: float = 0.30
    total_budget_ms: int = 1_500
    db_timeout_ms: int = 500

    @classmethod
    def from_env(cls) -> "RagConfig":
        return cls(
            enabled=_env_bool("RAG_ENABLED", True),
            embedding_provider=os.environ.get(
                "RAG_EMBEDDING_PROVIDER", "gemini"
            ).strip().lower(),
            embedding_model=os.environ.get(
                "RAG_EMBEDDING_MODEL", "gemini-embedding-2"
            ).strip(),
            embedding_dimension=_env_int("RAG_EMBEDDING_DIMENSION", 768),
            embedding_batch_size=_env_int("RAG_EMBEDDING_BATCH_SIZE", 16),
            embedding_timeout_ms=_env_int(
                "RAG_EMBEDDING_TIMEOUT_MS", 60_000
            ),
            query_embedding_cache_size=_env_int(
                "RAG_QUERY_EMBEDDING_CACHE_SIZE", 512
            ),
            identity_cache_ttl_ms=_env_int(
                "RAG_IDENTITY_CACHE_TTL_MS", 300_000
            ),
            top_k=_env_int("RAG_TOP_K", 6),
            final_chunks=_env_int("RAG_FINAL_CHUNKS", 4),
            max_context_tokens=_env_int("RAG_MAX_CONTEXT_TOKENS", 1_800),
            enable_hybrid_search=_env_bool("RAG_ENABLE_HYBRID_SEARCH", True),
            enable_reranker=_env_bool("RAG_ENABLE_RERANKER", False),
            enable_query_rewrite=_env_bool(
                "RAG_ENABLE_QUERY_REWRITE", False
            ),
            semantic_weight=_env_float("RAG_SEMANTIC_WEIGHT", 0.70),
            keyword_weight=_env_float("RAG_KEYWORD_WEIGHT", 0.30),
            total_budget_ms=_env_int("RAG_TOTAL_BUDGET_MS", 1_500),
            db_timeout_ms=_env_int("RAG_DB_TIMEOUT_MS", 500),
        )
