"""Supabase trace and session-persistence latency checks."""

from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

from fastapi import BackgroundTasks

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import main  # noqa: E402
from db_metrics import instrument_supabase_client, start_db_metrics, stop_db_metrics  # noqa: E402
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


def _reset_main_state() -> None:
    reset_session_states_for_tests()
    main._db_session_pk.clear()
    main._session_member_id.clear()
    main._auth_stage.clear()
    main._persisted_state_fingerprints.clear()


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


def run_all() -> int:
    tests = [
        test_hi_trace_has_zero_supabase_operations_and_metrics,
        test_cold_session_uses_insert_returned_safe_state_once,
        test_unchanged_state_does_not_issue_update,
        test_warm_session_lookup_has_no_supabase_call,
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
