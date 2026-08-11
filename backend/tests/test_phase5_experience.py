"""Backend-facing UX contract tests that avoid Gemini and Supabase."""

from __future__ import annotations

import sys
from contextlib import contextmanager
from pathlib import Path

from fastapi import BackgroundTasks

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import main
from session_state import AgentSessionState, reset_session_states_for_tests, save_session_state


@contextmanager
def patched(obj, name, value):
    original = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, original)


def test_live_handoff_is_deterministic_and_does_not_call_the_agent():
    session_id = "phase5-handoff"
    reset_session_states_for_tests()
    save_session_state(AgentSessionState(
        session_id=session_id,
        authenticated=True,
        member_id=17,
        auth_stage="complete",
    ))
    calls = []

    with (
        patched(main, "_get_or_create_db_session", lambda _sid: 1),
        patched(main, "_run_agent_turn", lambda *_args, **_kwargs: calls.append(True)),
        patched(main, "_persist_session_state", lambda *_args: None),
        patched(main, "synthesize_speech", lambda _text: None),
    ):
        response = main.agent_message(
            main.MessageRequest(session_id=session_id, text="I need a human representative."),
            BackgroundTasks(),
        )

    assert calls == []
    assert response.intent == "live_agent"
    assert response.structured_data == {
        "type": "live_agent",
        "data": {"type": "live_agent", "status": "mock_handoff"},
    }


def run_all() -> int:
    try:
        test_live_handoff_is_deterministic_and_does_not_call_the_agent()
        print("[PASS] test_live_handoff_is_deterministic_and_does_not_call_the_agent")
        print("1 passed | 0 failed | 1 total")
        return 0
    except Exception as exc:
        print(f"[FAIL] test_live_handoff_is_deterministic_and_does_not_call_the_agent: {exc}")
        print("0 passed | 1 failed | 1 total")
        return 1


if __name__ == "__main__":
    raise SystemExit(run_all())
