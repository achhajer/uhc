"""Standard-library Phase 2 structured-workflow tests.

Run with:
    python tests/test_phase2_workflow.py

These tests do not call Gemini or Supabase.
"""

from __future__ import annotations

import sys
from pathlib import Path
from contextlib import contextmanager

from fastapi import BackgroundTasks

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import main
from booking_guard import register_pending_booking, reset_pending_bookings_for_tests
from intent_router import current_step_for_intent, route_intent
from session_state import (
    AgentSessionState,
    apply_turn_result,
    reset_session_states_for_tests,
    save_session_state,
)


@contextmanager
def patched(obj, name, value):
    original = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, original)


def reset_state():
    reset_pending_bookings_for_tests()
    reset_session_states_for_tests()
    main._db_session_pk.clear()
    main._session_member_id.clear()
    main._auth_stage.clear()


def test_default_state_is_auth_and_verify():
    state = AgentSessionState(session_id="phase2-default")
    assert state.current_intent == "auth"
    assert state.current_step == "verify"
    assert state.pending_booking is False
    assert state.pending_booking_confirmed is False


def test_router_uses_deterministic_rules_and_pending_state():
    unauthenticated = AgentSessionState(session_id="phase2-router")
    assert route_intent("I have chest pain", unauthenticated).intent == "emergency"
    assert route_intent("Hello", unauthenticated).intent == "auth"

    authenticated = unauthenticated.model_copy(
        update={"authenticated": True, "auth_stage": "complete"}
    )
    assert route_intent("Is my knee MRI covered?", authenticated).intent == "coverage_check"
    assert route_intent("What will it cost out of pocket?", authenticated).intent == "cost_estimate"
    assert route_intent("Find in-network doctors in Phoenix", authenticated).intent == "provider_search"
    assert route_intent("What appointment slots are available?", authenticated).intent == "slot_search"
    assert route_intent("I need a human representative", authenticated).intent == "live_agent"

    pending = authenticated.model_copy(update={"pending_booking": True})
    assert route_intent("Yes", pending).intent == "booking_confirmation"
    assert route_intent("Change that time", pending).intent == "booking_change"

    procedure_pending = authenticated.model_copy(
        update={"pending_procedure_clarification": True}
    )
    assert route_intent(
        "Does my plan require a referral to see a specialist?",
        procedure_pending,
    ).intent == "insurance_explanation"


def test_state_transitions_from_auth_and_coverage_tools():
    state = AgentSessionState(session_id="phase2-transition")
    state = apply_turn_result(
        state,
        intent="auth",
        current_step="verify",
        user_text="1959",
        tool_results=[
            {
                "tool": "authenticate_member",
                "args": {},
                "result": {"authenticated": True, "member_id": 17},
            }
        ],
    )
    assert state.authenticated is True
    assert state.member_id == 17
    assert state.auth_stage == "complete"
    assert state.current_step == "understand_need"

    state = apply_turn_result(
        state,
        intent="coverage_check",
        current_step="coverage",
        user_text="Is my knee MRI covered?",
        tool_results=[
            {
                "tool": "check_coverage",
                "args": {"procedure_code": "CPT-73721"},
                "result": {"is_covered": True},
            }
        ],
    )
    assert state.coverage_checked is True
    assert state.procedure_code == "CPT-73721"
    assert state.current_step == "coverage"
    assert current_step_for_intent("provider_search", state) == "choose_provider"


def test_booking_state_is_exposed_without_member_or_auth_details():
    state = AgentSessionState(
        session_id="phase2-booking",
        authenticated=True,
        member_id=17,
        auth_stage="complete",
        current_step="confirm",
    )
    pending = register_pending_booking(
        "phase2-booking", 17, 53, 1826, "CPT-99213", "Dr. Sarah Mitchell", "2026-08-12T15:00:00Z"
    )
    updated = apply_turn_result(
        state,
        intent="booking_request",
        current_step="confirm",
        user_text="Book the first slot",
        tool_results=[
            {
                "tool": "book_appointment",
                "args": {},
                "result": {
                    "status": "confirmation_required",
                    "booked": False,
                },
            }
        ],
        pending_booking=pending.as_dict() if pending else None,
    )
    assert updated.pending_booking is True
    assert updated.pending_booking_confirmed is False
    assert updated.selected_provider_name == "Dr. Sarah Mitchell"


def test_message_response_contains_intent_step_and_actions_without_llm():
    session_id = "phase2-api"
    state = AgentSessionState(
        session_id=session_id,
        authenticated=True,
        member_id=17,
        auth_stage="complete",
        current_step="understand_need",
    )
    save_session_state(state)

    with (
        patched(main, "_get_or_create_db_session", lambda _sid: 1),
        patched(main, "_run_agent_turn", lambda *_args, **_kwargs: ("Coverage reply", [], {"llm_ms": 0.0, "tool_ms": 0.0})),
        patched(main, "_resolve_procedure_alias", lambda _text: {
            "matched": True,
            "ambiguous": False,
            "procedure_code": "CPT-73721",
            "description": "MRI knee without contrast",
            "matched_alias": "knee MRI",
            "typical_cost": 1100.0,
        }),
        patched(main, "_persist_session_state", lambda *_args: None),
        patched(main, "synthesize_speech", lambda _text: None),
    ):
        response = main.agent_message(
            main.MessageRequest(session_id=session_id, text="Is my knee MRI covered?"),
            BackgroundTasks(),
        )

    assert response.intent == "coverage_check"
    assert response.session_state["current_step"] == "coverage"
    assert response.session_state["authenticated"] is True
    assert response.ui_actions[0]["type"] == "check_cost"


def run_all() -> int:
    tests = [
        value for name, value in globals().items()
        if name.startswith("test_") and callable(value)
    ]
    failures = []
    for test in tests:
        reset_state()
        try:
            test()
            print(f"[PASS] {test.__name__}")
        except Exception as exc:
            failures.append((test.__name__, exc))
            print(f"[FAIL] {test.__name__}: {exc}")
    print(f"{len(tests) - len(failures)} passed | {len(failures)} failed | {len(tests)} total")
    for name, exc in failures:
        print(f"  {name}: {exc!r}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(run_all())
