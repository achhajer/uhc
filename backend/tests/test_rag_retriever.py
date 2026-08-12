"""Phase 5 standalone retrieval tests; no Gemini or Supabase network calls."""

from __future__ import annotations

import sys
import os
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag.config import RagConfig  # noqa: E402
from rag.embeddings import EmbeddingProvider  # noqa: E402
from rag.retriever import (  # noqa: E402
    PlanIsolationError,
    PlanScopedRetriever,
    RagAuthError,
    clear_query_embedding_cache_for_tests,
    reciprocal_rank_fusion,
)


class Response:
    def __init__(self, data):
        self.data = data


class Query:
    def __init__(self, database, table_name):
        self.database = database
        self.table_name = table_name
        self.filters: list[tuple[str, object]] = []

    def select(self, _fields):
        return self

    def eq(self, field, value):
        self.filters.append((field, value))
        return self

    def execute(self):
        rows = self.database.tables.get(self.table_name, [])
        return Response(
            [
                dict(row)
                for row in rows
                if all(row.get(field) == value for field, value in self.filters)
            ]
        )


class FakeDatabase:
    def __init__(self):
        self.tables = {
            "conversation_sessions": [
                {"session_id": 17, "member_id": 5, "authenticated": True},
                {"session_id": 18, "member_id": 5, "authenticated": False},
            ],
            "members": [{"member_id": 5, "plan_id": 1}],
            "plans": [
                {
                    "plan_id": 1,
                    "plan_code": "UHC-NAV-GOLD-2026-AZ",
                    "plan_name": "UHC Navigate Gold",
                    "plan_year": 2026,
                    "effective_date": "2026-01-01",
                    "termination_date": None,
                    "is_active": True,
                }
            ],
        }
        self.rpc_calls: list[tuple[str, dict]] = []
        self.rpc_rows: list[dict] = []

    def table(self, table_name):
        return Query(self, table_name)

    def rpc(self, name, params):
        self.rpc_calls.append((name, dict(params)))
        return _RpcQuery(self.rpc_rows)


class _RpcQuery:
    def __init__(self, rows):
        self.rows = rows

    def execute(self):
        return Response([dict(row) for row in self.rows])


class FakeEmbeddingProvider(EmbeddingProvider):
    model = "fake-embedding"
    dimension = 3

    def __init__(self):
        self.queries: list[str] = []

    def embed_query(self, text):
        self.queries.append(text)
        return [1.0, 0.0, 0.0]

    def embed_documents(self, texts):
        return [[1.0, 0.0, 0.0] for _ in texts]


def _chunk(
    chunk_id: int,
    content: str,
    *,
    content_hash: str | None = None,
    plan_id: int = 1,
    active: bool = True,
    fused_score: float = 0.02,
    semantic_score: float = 0.9,
    keyword_score: float = 0.5,
    semantic_rank: int = 1,
    keyword_rank: int = 1,
):
    return {
        "chunk_id": chunk_id,
        "document_id": 100,
        "plan_id": plan_id,
        "plan_code": "UHC-NAV-GOLD-2026-AZ",
        "section_title": "Diagnostic Imaging",
        "subsection_title": None,
        "page_start": None,
        "page_end": None,
        "chunk_index": chunk_id,
        "content": content,
        "embedding_text": content,
        "token_count": 8,
        "metadata": {"source": "test"},
        "content_hash": content_hash,
        "document_is_active": active,
        "semantic_score": semantic_score,
        "keyword_score": keyword_score,
        "fused_score": fused_score,
        "semantic_rank": semantic_rank,
        "keyword_rank": keyword_rank,
    }


def _retriever(database, provider, *, max_context_tokens=1800):
    return PlanScopedRetriever(
        client=database,
        embedding_provider=provider,
        config=RagConfig(
            embedding_model=provider.model,
            embedding_dimension=provider.dimension,
            top_k=6,
            final_chunks=4,
            max_context_tokens=max_context_tokens,
        ),
    )


def test_retrieval_resolves_plan_and_sends_only_server_side_plan_filter():
    database = FakeDatabase()
    database.rpc_rows = [
        _chunk(1, "MRI is covered after prior authorization.", content_hash="a"),
        _chunk(2, "MRI is covered after prior authorization.", content_hash="a"),
        _chunk(3, "The specialist copay is thirty dollars.", content_hash="b", fused_score=0.01),
        _chunk(4, "This inactive document must not be returned.", active=False),
    ]
    provider = FakeEmbeddingProvider()

    result = _retriever(database, provider).retrieve(
        session_id="17",
        query="Is an MRI covered?",
    )

    assert result.resolved_plan["plan_code"] == "UHC-NAV-GOLD-2026-AZ"
    assert provider.queries == ["Is an MRI covered?"]
    assert len(result.chunks) == 2
    assert {chunk.chunk_id for chunk in result.chunks} == {1, 3}
    assert database.rpc_calls[0][0] == "hybrid_search_plan_chunks"
    assert database.rpc_calls[0][1]["filter_plan_id"] == 1
    assert database.rpc_calls[0][1]["query_embedding"] == "[1,0,0]"
    assert "UHC-NAV-GOLD-2026-AZ" in result.context_text
    assert result.confidence > 0
    assert result.timings_ms["total_ms"] >= 0


def test_unauthenticated_session_cannot_embed_or_retrieve():
    database = FakeDatabase()
    provider = FakeEmbeddingProvider()

    try:
        _retriever(database, provider).retrieve(
            session_id="18",
            query="What is covered?",
        )
    except RagAuthError as exc:
        assert "not authenticated" in str(exc)
    else:
        raise AssertionError("unauthenticated retrieval was accepted")

    assert provider.queries == []
    assert database.rpc_calls == []


def test_wrong_plan_result_fails_closed_without_returning_cross_plan_content():
    database = FakeDatabase()
    database.rpc_rows = [_chunk(99, "A different plan's benefit.", plan_id=2)]

    try:
        _retriever(database, FakeEmbeddingProvider()).retrieve(
            session_id="17",
            query="What is covered?",
        )
    except PlanIsolationError:
        pass
    else:
        raise AssertionError("cross-plan retrieval did not fail closed")


def test_rank_fusion_is_deterministic_and_rewards_both_branches():
    fused = reciprocal_rank_fusion(
        [
            {"chunk_id": 1, "score": 0.9},
            {"chunk_id": 2, "score": 0.8},
        ],
        [
            {"chunk_id": 2, "score": 0.9},
            {"chunk_id": 3, "score": 0.8},
        ],
    )

    assert [row["chunk_id"] for row in fused] == [2, 1, 3]
    assert fused[0]["semantic_rank"] == 2
    assert fused[0]["keyword_rank"] == 1
    assert fused[0]["fused_score"] > fused[1]["fused_score"]


def test_context_budget_caps_output_and_preserves_source_metadata():
    database = FakeDatabase()
    database.rpc_rows = [
        _chunk(1, "word " * 80, content_hash="long-a", fused_score=0.03),
        _chunk(2, "word " * 80, content_hash="long-b", fused_score=0.02),
    ]

    result = _retriever(database, FakeEmbeddingProvider(), max_context_tokens=30).retrieve(
        session_id="17",
        query="benefit details",
    )

    assert len(result.chunks) == 1
    assert result.sections[0]["section_title"] == "Diagnostic Imaging"
    assert "SOURCE 1" in result.context_text
    assert len(result.context_text.split()) < 45


def test_query_embedding_cache_is_bounded_and_reuses_normalized_queries():
    clear_query_embedding_cache_for_tests()
    database = FakeDatabase()
    database.rpc_rows = [_chunk(1, "MRI authorization", content_hash="cache")]
    provider = FakeEmbeddingProvider()
    retriever = _retriever(database, provider)

    first = retriever.retrieve(session_id="17", query="MRI  authorization")
    second = retriever.retrieve(session_id="17", query=" mri authorization ")

    assert provider.queries == ["MRI  authorization"]
    assert first.timings_ms["embedding_cache_hit"] == 0.0
    assert second.timings_ms["embedding_cache_hit"] == 1.0


def test_rag_debug_endpoint_is_development_only_and_uses_server_session_map():
    import main
    from fastapi.testclient import TestClient

    class FakeResult:
        def as_dict(self):
            return {
                "resolved_plan": {"plan_id": 1, "plan_code": "UHC-NAV-GOLD-2026-AZ"},
                "chunks": [],
                "sections": [],
                "confidence": 0.0,
                "timings_ms": {"total_ms": 0.1},
            }

    client = TestClient(main.app)
    with patch.dict(
        os.environ,
        {"RAG_DEBUG_ENDPOINT": "true", "APP_ENV": "production"},
        clear=False,
    ):
        response = client.post(
            "/agent/debug/rag",
            json={"session_id": "debug-session", "query": "What is covered?"},
        )
    assert response.status_code == 404

    original_pk = main._db_session_pk.get("debug-session")
    main._db_session_pk["debug-session"] = 17
    try:
        with patch.dict(
            os.environ,
            {"RAG_DEBUG_ENDPOINT": "true", "APP_ENV": "development"},
            clear=False,
        ), patch.object(
            main,
            "retrieve_plan_context",
            lambda **kwargs: (
                assert_debug_kwargs(kwargs),
                FakeResult(),
            )[1],
        ):
            response = client.post(
                "/agent/debug/rag",
                json={"session_id": "debug-session", "query": "What is covered?"},
            )
        assert response.status_code == 200
        assert response.json()["resolved_plan"]["plan_id"] == 1
    finally:
        if original_pk is None:
            main._db_session_pk.pop("debug-session", None)
        else:
            main._db_session_pk["debug-session"] = original_pk


def assert_debug_kwargs(kwargs):
    assert kwargs["session_id"] == "debug-session"
    assert kwargs["query"] == "What is covered?"
    assert "supabase_client" in kwargs
    assert "session_pk_resolver" in kwargs


def run_all() -> int:
    tests = [
        test_retrieval_resolves_plan_and_sends_only_server_side_plan_filter,
        test_unauthenticated_session_cannot_embed_or_retrieve,
        test_wrong_plan_result_fails_closed_without_returning_cross_plan_content,
        test_rank_fusion_is_deterministic_and_rewards_both_branches,
        test_context_budget_caps_output_and_preserves_source_metadata,
        test_query_embedding_cache_is_bounded_and_reuses_normalized_queries,
        test_rag_debug_endpoint_is_development_only_and_uses_server_session_map,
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
