"""Phase 1/2 foundation checks that do not require a live Supabase database."""

from __future__ import annotations

import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "db"
sys.path.insert(0, str(ROOT))

EXPECTED_PLAN_CODES = {
    "UHC-CHOICE-BRONZE-2026-AZ",
    "UHC-CHOICE-SILVER-2026-AZ",
    "UHC-NAV-GOLD-2026-AZ",
    "UHC-ESSENTIAL-HMO-2026-AZ",
    "UHC-CHOICE-PLATINUM-2026-AZ",
}


def test_schema_declares_plan_identity_and_vector_storage():
    schema = (DB / "schema.sql").read_text(encoding="utf-8")
    for field in (
        "plan_code",
        "plan_year",
        "effective_date",
        "termination_date",
        "is_active",
    ):
        assert field in schema
    assert "CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA extensions" in schema
    assert "CREATE TABLE IF NOT EXISTS plan_documents" in schema
    assert "CREATE TABLE IF NOT EXISTS plan_document_chunks" in schema
    assert "extensions.vector(768)" in schema
    assert "idx_plan_chunks_fts" in schema
    assert "idx_plan_chunks_embedding_hnsw" in schema
    assert "hybrid_search_plan_chunks" in schema


def test_plan_identity_migration_backfills_and_enforces_identity():
    migration = (DB / "migration_005_plan_identity.sql").read_text(encoding="utf-8")
    for field in (
        "plan_code",
        "plan_year",
        "effective_date",
        "termination_date",
        "is_active",
    ):
        assert f"ADD COLUMN IF NOT EXISTS {field}" in migration
    assert "ALTER TABLE plans ALTER COLUMN plan_code SET NOT NULL" in migration
    assert "CREATE UNIQUE INDEX IF NOT EXISTS idx_plans_plan_code" in migration
    assert "UHC-NAV-GOLD-2026-AZ" in migration
    assert "UHC-PLAN-' || LPAD(plan_id::TEXT, 6, '0')" in migration


def test_rag_storage_migration_is_plan_ready_and_idempotent():
    migration = (DB / "migration_006_rag_plan_knowledge.sql").read_text(encoding="utf-8")
    assert "CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA extensions" in migration
    assert "plan_id           INT NOT NULL REFERENCES plans(plan_id) ON DELETE CASCADE" in migration
    assert "document_id       BIGINT NOT NULL REFERENCES plan_documents(document_id) ON DELETE CASCADE" in migration
    assert "UNIQUE(document_id, chunk_index)" in migration
    assert "fts               TSVECTOR GENERATED ALWAYS" in migration
    assert "embedding         extensions.vector(768)" in migration
    for index_name in (
        "idx_plan_docs_plan",
        "idx_plan_chunks_plan",
        "idx_plan_chunks_document",
        "idx_plan_chunks_fts",
        "idx_plan_chunks_embedding_hnsw",
    ):
        assert index_name in migration


def test_rag_hybrid_search_migration_is_plan_filtered_and_ranked():
    migration = (DB / "migration_007_rag_hybrid_search.sql").read_text(encoding="utf-8")
    assert "CREATE OR REPLACE FUNCTION public.hybrid_search_plan_chunks" in migration
    assert "query_embedding   extensions.vector(768)" in migration
    assert "WHERE c.plan_id = filter_plan_id" in migration
    assert "d.plan_id = filter_plan_id" in migration
    assert "d.is_active = TRUE" in migration
    assert "d.effective_date <= CURRENT_DATE" in migration
    assert "d.termination_date >= CURRENT_DATE" in migration
    assert "WHERE e.embedding IS NOT NULL" in migration
    assert "websearch_to_tsquery('english'" in migration
    assert "fused_score" in migration
    assert "semantic_rank" in migration
    assert "keyword_rank" in migration
    assert "REVOKE EXECUTE ON FUNCTION public.hybrid_search_plan_chunks" in migration
    assert "GRANT EXECUTE ON FUNCTION public.hybrid_search_plan_chunks" in migration


def test_seed_has_stable_identity_for_every_seeded_plan():
    seed = (DB / "seed.py").read_text(encoding="utf-8")
    for plan_code in EXPECTED_PLAN_CODES:
        assert f'"plan_code": "{plan_code}"' in seed
    assert seed.count('"plan_year": 2026') == len(EXPECTED_PLAN_CODES)
    assert seed.count('"effective_date": "2026-01-01"') == len(EXPECTED_PLAN_CODES)
    assert seed.count('"is_active": True') == len(EXPECTED_PLAN_CODES)


class _FakeResponse:
    def __init__(self, data):
        self.data = data


class _FakeQuery:
    def __init__(self, table_name, rows):
        self.table_name = table_name
        self.rows = rows
        self.operation = "select"

    def select(self, _fields):
        self.operation = "select"
        return self

    def insert(self, _payload):
        self.operation = "insert"
        return self

    def update(self, _payload):
        self.operation = "update"
        return self

    def eq(self, _field, _value):
        return self

    def execute(self):
        if self.table_name == "conversation_sessions" and self.operation == "insert":
            return _FakeResponse([{"session_id": 99, "auth_attempts": 0}])
        if self.table_name == "conversation_sessions" and self.operation == "select":
            return _FakeResponse([])
        if self.operation == "update":
            return _FakeResponse([])
        return _FakeResponse(self.rows)


class _FakeSupabase:
    def __init__(self, rows):
        self.rows = rows

    def table(self, table_name):
        return _FakeQuery(table_name, self.rows.get(table_name, []))


def test_runtime_profile_and_auth_expose_server_side_plan_identity():
    import tools

    plan = {
        "plan_id": 3,
        "plan_code": "UHC-NAV-GOLD-2026-AZ",
        "plan_name": "UHC Navigate Gold",
        "plan_year": 2026,
        "effective_date": "2026-01-01",
        "termination_date": None,
        "is_active": True,
        "deductible_total": 750,
        "oop_max": 3000,
        "default_coinsurance_pct": 10,
        "specialist_copay": 30,
        "pcp_copay": 15,
    }
    member = {
        "member_id": 7,
        "name": "Demo Member",
        "email": "demo@example.com",
        "plan_id": 3,
        "deductible_met": 200,
        "oop_met": 300,
        "preferred_city": "Phoenix",
        "plans": plan,
    }
    original_client = tools._supabase
    original_session_map = dict(tools._session_pk_map)
    try:
        tools._supabase = _FakeSupabase({"members": [member]})
        profile = tools.get_member_profile(7)
        assert profile["plan_code"] == "UHC-NAV-GOLD-2026-AZ"
        assert profile["plan_year"] == 2026
        assert profile["is_active"] is True

        tools._supabase = _FakeSupabase({"members": [member]})
        auth = tools.authenticate_member("foundation-test", "4002", 1959)
        assert auth["plan_id"] == 3
        assert auth["plan_code"] == "UHC-NAV-GOLD-2026-AZ"
        assert auth["effective_date"] == "2026-01-01"
    finally:
        tools._supabase = original_client
        tools._session_pk_map.clear()
        tools._session_pk_map.update(original_session_map)


def run_all() -> int:
    tests = [
        test_schema_declares_plan_identity_and_vector_storage,
        test_plan_identity_migration_backfills_and_enforces_identity,
        test_rag_storage_migration_is_plan_ready_and_idempotent,
        test_rag_hybrid_search_migration_is_plan_filtered_and_ranked,
        test_seed_has_stable_identity_for_every_seeded_plan,
        test_runtime_profile_and_auth_expose_server_side_plan_identity,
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
