"""RAG identity-cache, resolution-collapse, and latency instrumentation tests."""

from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag.config import RagConfig  # noqa: E402
from rag.embeddings import EmbeddingProvider  # noqa: E402
from rag.models import PlanRecord  # noqa: E402
from rag.retriever import (  # noqa: E402
    AuthenticatedPlanSession,
    PlanScopedRetriever,
    clear_authenticated_plan_cache_for_tests,
    get_cached_authenticated_plan_session,
    remember_authenticated_plan_session,
)


_PLAN = {
    "plan_id": 1,
    "plan_code": "UHC-NAV-GOLD-2026-AZ",
    "plan_name": "UHC Navigate Gold",
    "plan_year": 2026,
    "effective_date": "2026-01-01",
    "termination_date": None,
    "is_active": True,
}


class _Query:
    def __init__(self, database: "_Database", table_name: str):
        self.database = database
        self.table_name = table_name
        self.fields = "*"
        self.filters: list[tuple[str, object]] = []

    def select(self, fields):
        self.fields = fields
        return self

    def eq(self, field, value):
        self.filters.append((field, value))
        return self

    def execute(self):
        self.database.calls.append((self.table_name, self.fields))
        if self.table_name == "conversation_sessions":
            if self.database.joined:
                return SimpleNamespace(
                    data=[
                        {
                            "session_id": 17,
                            "member_id": 5,
                            "authenticated": True,
                            "members": {
                                "member_id": 5,
                                "plan_id": 1,
                                "plans": dict(_PLAN),
                            },
                        }
                    ]
                )
            return SimpleNamespace(
                data=[
                    {
                        "session_id": 17,
                        "member_id": 5,
                        "authenticated": True,
                    }
                ]
            )
        if self.table_name == "members":
            return SimpleNamespace(data=[{"member_id": 5, "plan_id": 1}])
        if self.table_name == "plans":
            return SimpleNamespace(data=[dict(_PLAN)])
        return SimpleNamespace(data=[])


class _RpcQuery:
    def __init__(self, database: "_Database"):
        self.database = database

    def execute(self):
        self.database.calls.append(("hybrid_search_plan_chunks", "rpc"))
        return SimpleNamespace(data=[])


class _Database:
    def __init__(self, *, joined: bool):
        self.joined = joined
        self.calls: list[tuple[str, str]] = []

    def table(self, table_name):
        return _Query(self, table_name)

    def rpc(self, _name, _params):
        return _RpcQuery(self)


class _Embedding(EmbeddingProvider):
    model = "test-embedding"
    dimension = 3

    def embed_query(self, _text):
        return [1.0, 0.0, 0.0]

    def embed_documents(self, texts):
        return [[1.0, 0.0, 0.0] for _ in texts]


def _retriever(database, **kwargs):
    return PlanScopedRetriever(
        client=database,
        embedding_provider=_Embedding(),
        config=RagConfig(
            embedding_model="test-embedding",
            embedding_dimension=3,
        ),
        **kwargs,
    )


def _cached_context(db_session_id=17, member_id=5, plan_id=1):
    return AuthenticatedPlanSession(
        db_session_id=db_session_id,
        member_id=member_id,
        plan=PlanRecord(
            plan_id=plan_id,
            plan_code=_PLAN["plan_code"],
            plan_name=_PLAN["plan_name"],
            plan_year=_PLAN["plan_year"],
            effective_date=_PLAN["effective_date"],
            termination_date=_PLAN["termination_date"],
            is_active=True,
        ),
    )


def test_authenticated_cache_skips_session_member_and_plan_queries():
    clear_authenticated_plan_cache_for_tests()
    remember_authenticated_plan_session("voice-session", _cached_context())
    database = _Database(joined=False)

    result = _retriever(
        database,
        session_pk_resolver=lambda _session_id: 17,
        authenticated_plan_resolver=lambda session_id, ttl_ms: (
            get_cached_authenticated_plan_session(
                session_id,
                db_session_id=17,
                member_id=5,
                ttl_ms=ttl_ms,
            )
        ),
    ).retrieve(session_id="voice-session", query="prior authorization")

    assert [table for table, _fields in database.calls] == [
        "hybrid_search_plan_chunks"
    ]
    assert result.resolved_plan["plan_id"] == 1
    assert result.timings_ms["identity_cache_hit"] == 1.0
    assert result.timings_ms["resolution_query_count"] == 0.0
    assert result.timings_ms["member_resolution_ms"] == 0.0
    assert result.timings_ms["plan_resolution_ms"] == 0.0
    for key in (
        "plan_session_resolution_ms",
        "embedding_ms",
        "retrieval_ms",
        "postprocess_ms",
        "RAG_total_ms",
    ):
        assert key in result.timings_ms


def test_relationship_select_collapses_cold_resolution_to_one_query():
    database = _Database(joined=True)
    result = _retriever(
        database,
        session_pk_resolver=lambda _session_id: 17,
    ).retrieve(session_id="cold-session", query="prior authorization")

    assert [table for table, _fields in database.calls] == [
        "conversation_sessions",
        "hybrid_search_plan_chunks",
    ]
    assert result.timings_ms["resolution_query_count"] == 1.0
    assert result.timings_ms["member_resolution_ms"] == 0.0
    assert result.timings_ms["plan_resolution_ms"] == 0.0
    assert result.resolved_plan["plan_code"] == _PLAN["plan_code"]


def test_cached_context_must_match_server_session_and_member_mapping():
    clear_authenticated_plan_cache_for_tests()
    remember_authenticated_plan_session("safe-session", _cached_context())

    assert (
        get_cached_authenticated_plan_session(
            "safe-session",
            db_session_id=999,
            member_id=5,
        )
        is None
    )
    clear_authenticated_plan_cache_for_tests()
    remember_authenticated_plan_session("safe-session", _cached_context())
    assert (
        get_cached_authenticated_plan_session(
            "safe-session",
            db_session_id=17,
            member_id=999,
        )
        is None
    )


def test_inactive_plan_is_not_cached():
    clear_authenticated_plan_cache_for_tests()
    inactive = AuthenticatedPlanSession(
        db_session_id=17,
        member_id=5,
        plan=PlanRecord(
            plan_id=1,
            plan_code=_PLAN["plan_code"],
            plan_name=_PLAN["plan_name"],
            plan_year=2026,
            effective_date="2026-01-01",
            termination_date=None,
            is_active=False,
        ),
    )
    remember_authenticated_plan_session("inactive-session", inactive)
    assert get_cached_authenticated_plan_session("inactive-session") is None


def run_all() -> int:
    tests = [
        test_authenticated_cache_skips_session_member_and_plan_queries,
        test_relationship_select_collapses_cold_resolution_to_one_query,
        test_cached_context_must_match_server_session_and_member_mapping,
        test_inactive_plan_is_not_cached,
    ]
    failures = 0
    for test in tests:
        try:
            test()
        except Exception as exc:
            failures += 1
            print(f"[FAIL] {test.__name__}: {exc}")
        else:
            print(f"[PASS] {test.__name__}")
    print(f"{len(tests) - failures} passed | {failures} failed | {len(tests)} total")
    return failures


if __name__ == "__main__":
    raise SystemExit(run_all())
