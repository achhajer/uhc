"""Supabase trace and session-persistence latency checks."""

from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

from fastapi import BackgroundTasks

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import main  # noqa: E402
from db_metrics import (  # noqa: E402
    DbMetrics,
    db_query_context,
    instrument_supabase_client,
    start_db_metrics,
    stop_db_metrics,
)
from session_state import (  # noqa: E402
    default_session_state,
    reset_session_states_for_tests,
    state_to_dict,
)


class _FakeQuery:
    def __init__(self, owner: "_FakeSupabase", table: str):
        self.owner = owner
        self.table = table
        self.operation = "select"

    def insert(self, payload):
        self.operation = "insert"
        self.owner.operations.append((self.table, "insert", payload))
        return self

    def select(self, fields):
        # This is a PostgREST returning modifier after INSERT, not another
        # network request.  The instrumentation must retain operation=insert.
        operation = "returning" if self.operation == "insert" else "select"
        self.owner.operations.append((self.table, operation, fields))
        if self.operation != "insert":
            self.operation = "select"
        return self

    def update(self, payload):
        self.operation = "update"
        self.owner.operations.append((self.table, "update", payload))
        return self

    def eq(self, field, value):
        self.owner.operations.append((self.table, "filter", field, value))
        return self

    def execute(self):
        self.owner.execute_operations.append((self.table, self.operation))
        if self.operation == "insert":
            return SimpleNamespace(
                data=[
                    {
                        "session_id": 901,
                        "authenticated": False,
                        "member_id": None,
                        "state_json": state_to_dict(
                            default_session_state("cold-session")
                        ),
                    }
                ]
            )
        if self.operation == "select":
            return SimpleNamespace(data=[])
        return SimpleNamespace(data=[])


class _FakeSupabase:
    def __init__(self):
        self.operations = []
        self.execute_operations = []

    def table(self, table: str):
        return _FakeQuery(self, table)


class _TranscriptQuery:
    def __init__(self, owner: "_TranscriptSupabase"):
        self.owner = owner
        self.operation = "select"
        self.payload = None

    def select(self, _fields):
        self.operation = "select"
        return self

    def update(self, payload):
        self.operation = "update"
        self.payload = payload
        return self

    def eq(self, *_args):
        return self

    def execute(self):
        self.owner.execute_operations.append(self.operation)
        if self.operation == "select":
            return SimpleNamespace(data=[{"transcript_json": list(self.owner.transcript)}])
        self.owner.transcript = list((self.payload or {}).get("transcript_json") or [])
        return SimpleNamespace(data=[{}])


class _TranscriptSupabase:
    def __init__(self):
        self.transcript = []
        self.execute_operations = []

    def table(self, _table):
        return _TranscriptQuery(self)


def _reset_main_state() -> None:
    reset_session_states_for_tests()
    main._db_session_pk.clear()
    main._session_member_id.clear()
    main._auth_stage.clear()
    main._persisted_state_fingerprints.clear()
    main._transcript_cache.clear()
    main._transcript_cache_locks.clear()


def test_hi_trace_has_zero_supabase_operations_and_metrics():
    """The greeting must not create or hydrate a DB session."""
    _reset_main_state()
    fake = _FakeSupabase()
    original = main._supabase
    main._supabase = instrument_supabase_client(fake)
    try:
        response = main.agent_message(
            main.MessageRequest(session_id="trace-hi", text="Hi"),
            BackgroundTasks(),
        )
    finally:
        main._supabase = original

    assert fake.execute_operations == []
    assert response.timing["db_query_count"] == 0
    assert response.timing["db_total_ms"] == 0.0
    assert response.timing["supabase_call_count"] == 0
    assert response.timing["supabase_total_ms"] == 0.0
    assert response.timing["db_queries"] == []
    assert response.timing["llm_ms"] == 0.0
    assert response.session_state["authenticated"] is False
    assert response.session_state["current_step"] == "verify"


def test_cold_session_uses_insert_returned_safe_state_once():
    """Creation hydrates returned state instead of SELECTing and UPDATEing it."""
    _reset_main_state()
    fake = _FakeSupabase()
    original = main._supabase
    main._supabase = instrument_supabase_client(fake)
    token, _metrics = start_db_metrics()
    try:
        db_pk = main._get_or_create_db_session("cold-session")
        state = main._ensure_session_state("cold-session", db_pk)
        snapshot = main.db_metrics_snapshot()
    finally:
        stop_db_metrics(token)
        main._supabase = original

    assert db_pk == 901
    assert state.authenticated is False
    assert state.member_id is None
    assert state.current_intent == "auth"
    assert state.current_step == "verify"
    assert fake.execute_operations == [("conversation_sessions", "insert")]
    assert snapshot["db_query_count"] == 1
    assert snapshot["supabase_call_count"] == 1
    assert snapshot["supabase_total_ms"] == snapshot["db_total_ms"]
    assert snapshot["db_queries"][0]["operation"] == "insert"


def test_unchanged_state_does_not_issue_update():
    _reset_main_state()
    fake = _FakeSupabase()
    original = main._supabase
    main._supabase = instrument_supabase_client(fake)
    token, _metrics = start_db_metrics()
    try:
        state = default_session_state("warm-session")
        main._db_session_pk[state.session_id] = 902
        main._remember_persisted_state(902, state)
        main._persist_session_state(902, state)
        snapshot = main.db_metrics_snapshot()
    finally:
        stop_db_metrics(token)
        main._supabase = original

    assert fake.execute_operations == []
    assert snapshot["db_query_count"] == 0
    assert snapshot["db_total_ms"] == 0.0


def test_warm_session_lookup_has_no_supabase_call():
    _reset_main_state()
    fake = _FakeSupabase()
    original = main._supabase
    main._supabase = instrument_supabase_client(fake)
    token, _metrics = start_db_metrics()
    try:
        main._db_session_pk["warm-session"] = 903
        assert main._get_or_create_db_session("warm-session") == 903
        snapshot = main.db_metrics_snapshot()
    finally:
        stop_db_metrics(token)
        main._supabase = original

    assert fake.execute_operations == []
    assert snapshot["db_query_count"] == 0


def test_warm_transcript_append_hydrates_once_then_uses_one_update():
    _reset_main_state()
    fake = _TranscriptSupabase()
    original = main._supabase
    main._supabase = instrument_supabase_client(fake)
    token, _metrics = start_db_metrics()
    try:
        main._append_to_transcript(904, "A normal question", "A safe answer.", [])
        main._append_to_transcript(904, "A second question", "A second answer.", [])
        snapshot = main.db_metrics_snapshot()
    finally:
        stop_db_metrics(token)
        main._supabase = original

    assert fake.execute_operations == ["select", "update", "update"]
    assert snapshot["db_query_count"] == 3
    assert [query["stage"] for query in snapshot["db_queries"]] == [
        "transcript_hydration",
        "transcript_persist",
        "transcript_persist",
    ]


def test_db_trace_records_relative_window_and_critical_classification():
    metrics = DbMetrics()
    with db_query_context(
        stage="retrieval",
        blocking_first_audio=True,
        result_needed_by_next_stage=True,
        critical_path=True,
    ):
        metrics.record("rpc:hybrid_search_plan_chunks", "rpc", 12.0)
    with db_query_context(
        stage="transcript_persist",
        blocking_first_audio=False,
        result_needed_by_next_stage=False,
        critical_path=False,
    ):
        metrics.record("conversation_sessions", "update", 8.0)

    snapshot = metrics.snapshot()
    first, second = snapshot["db_queries"]
    assert first["start_ms"] <= first["end_ms"]
    assert first["critical_path"] is True
    assert second["critical_path"] is False
    assert snapshot["retrieval_rpc_ms"] == 12.0
    assert snapshot["supabase_call_count"] == 2
    assert snapshot["supabase_total_ms"] == 20.0
    assert snapshot["transcript_db_ms"] == 8.0
    assert snapshot["state_read_ms"] == 0.0
    assert snapshot["structured_tool_db_ms"] == 0.0
    assert snapshot["supabase_critical_path_ms"] == 12.0
    assert snapshot["noncritical_db_ms"] == 8.0


def run_all() -> int:
    tests = [
        test_hi_trace_has_zero_supabase_operations_and_metrics,
        test_cold_session_uses_insert_returned_safe_state_once,
        test_unchanged_state_does_not_issue_update,
        test_warm_session_lookup_has_no_supabase_call,
        test_warm_transcript_append_hydrates_once_then_uses_one_update,
        test_db_trace_records_relative_window_and_critical_classification,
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
