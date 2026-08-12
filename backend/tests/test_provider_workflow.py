"""Deterministic provider-choice workflow tests; no Gemini or Supabase calls."""

from __future__ import annotations

import sys
from contextlib import contextmanager
from pathlib import Path

from fastapi import BackgroundTasks

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import agent
import logger
import main
from booking_guard import get_pending_booking, reset_pending_bookings_for_tests
from provider_selection import resolve_provider_choice
from session_state import (
    AgentSessionState,
    apply_turn_result,
    get_session_state,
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


PROVIDERS = [
    {
        "provider_id": 101,
        "name": "Dr. Robert Chen",
        "specialty": "Cardiology",
        "city": "Phoenix",
        "address": "100 Main St",
        "is_optum": True,
    },
    {
        "provider_id": 102,
        "name": "Dr. Angela Torres",
        "specialty": "Cardiology",
        "city": "Phoenix",
        "address": "200 Main St",
        "is_optum": False,
    },
]


def test_provider_choice_requires_name_or_ordinal():
    assert resolve_provider_choice("Dr. Robert Chen", PROVIDERS)["provider_id"] == 101
    assert resolve_provider_choice("the second one", PROVIDERS)["provider_id"] == 102
    assert resolve_provider_choice("Book with the first Optum provider", list(reversed(PROVIDERS)))["provider_id"] == 101
    assert resolve_provider_choice("Which one would you like?", PROVIDERS) is None


def test_provider_search_never_auto_selects_even_one_result():
    state = AgentSessionState(session_id="provider-state", authenticated=True, member_id=17)
    updated = apply_turn_result(
        state,
        intent="provider_search",
        current_step="choose_provider",
        user_text="Find a cardiologist",
        tool_results=[{
            "tool": "find_innetwork_providers",
            "args": {"specialty": "Cardiology", "city": "Phoenix"},
            "result": PROVIDERS[:1],
        }],
    )
    assert updated.selected_provider_id is None
    assert updated.selected_provider_name is None
    assert updated.provider_options[0]["provider_id"] == 101


def test_agent_tools_block_model_side_provider_advance():
    session_id = "provider-tool-guard"
    save_session_state(AgentSessionState(
        session_id=session_id,
        authenticated=True,
        member_id=17,
        current_step="choose_provider",
        provider_options=PROVIDERS,
    ))
    token = logger.active_session_id.set(session_id)
    try:
        slots_result = agent.get_available_slots.invoke({"provider_id": 101})
        booking_result = agent.book_appointment.invoke({
            "member_id": 17,
            "provider_id": 101,
            "slot_id": 9001,
            "procedure_code": "CPT-99213",
        })
    finally:
        logger.active_session_id.reset(token)

    assert slots_result["status"] == "provider_selection_required"
    assert booking_result["status"] == "provider_selection_required"
    assert get_pending_booking(session_id) is None


def test_message_replaces_model_auto_progression_with_provider_prompt():
    session_id = "provider-auto-progression"
    save_session_state(AgentSessionState(
        session_id=session_id,
        authenticated=True,
        member_id=17,
        auth_stage="complete",
    ))
    model_tools = [
        {
            "tool": "find_innetwork_providers",
            "args": {"specialty": "Cardiology", "city": "Phoenix"},
            "result": PROVIDERS,
        },
        {
            "tool": "get_available_slots",
            "args": {"provider_id": 101},
            "result": {"status": "provider_selection_required"},
        },
    ]

    with (
        patched(main, "_get_or_create_db_session", lambda _sid: 1),
        patched(main, "_run_agent_turn", lambda *_args, **_kwargs: (
            "Sure, I will book Robert Chen.",
            model_tools,
            {"llm_ms": 1.0, "tool_ms": 0.0},
        )),
        patched(main, "_persist_session_state", lambda *_args: None),
        patched(main, "synthesize_speech", lambda _text: None),
    ):
        response = main.agent_message(
            main.MessageRequest(session_id=session_id, text="Can you book a cardiologist?"),
            BackgroundTasks(),
        )

    assert response.intent == "provider_search"
    assert response.structured_data["type"] == "find_innetwork_providers"
    assert response.session_state["selected_provider_id"] is None
    assert "which provider" in response.reply_text.lower()


def test_explicit_typed_provider_name_advances_to_slots():
    session_id = "provider-explicit-choice"
    save_session_state(AgentSessionState(
        session_id=session_id,
        authenticated=True,
        member_id=17,
        auth_stage="complete",
        current_step="choose_provider",
        provider_options=PROVIDERS,
        specialty="Cardiology",
        city="Phoenix",
    ))

    with (
        patched(main, "_get_or_create_db_session", lambda _sid: 1),
        patched(main, "_get_provider", lambda _provider_id: {
            **PROVIDERS[0],
            "in_network": True,
        }),
        patched(main, "_get_available_slots", lambda _provider_id: [{
            "slot_id": 9001,
            "datetime": "2026-08-13T09:00:00Z",
            "datetime_display": "Thu Aug 13 at 9 AM",
        }]),
        patched(main, "_run_agent_turn", lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("provider choice should not call the model")
        )),
        patched(main, "_persist_session_state", lambda *_args: None),
        patched(main, "synthesize_speech", lambda _text: None),
    ):
        response = main.agent_message(
            main.MessageRequest(session_id=session_id, text="Dr. Robert Chen"),
            BackgroundTasks(),
        )

    assert response.intent == "slot_search", response
    assert response.structured_data["type"] == "get_available_slots", response.structured_data
    assert response.session_state["selected_provider_id"] == 101, response.session_state
    assert response.session_state["selected_provider_name"] == "Dr. Robert Chen", response.session_state


def test_explicit_spoken_time_keeps_selected_provider_and_stages_booking():
    session_id = "provider-time-follow-up"
    save_session_state(AgentSessionState(
        session_id=session_id,
        authenticated=True,
        member_id=17,
        auth_stage="complete",
        current_step="choose_provider",
        provider_options=PROVIDERS,
        specialty="Cardiology",
        city="Phoenix",
    ))
    slot = {
        "slot_id": 9001,
        "datetime": "2026-08-13T14:00:00Z",
        "datetime_display": "Thu Aug 13 at 7:30 PM",
        "is_booked": False,
    }

    def fail_model(*_args, **_kwargs):
        raise AssertionError("an explicit time choice must not restart provider search")

    with (
        patched(main, "_get_or_create_db_session", lambda _sid: 1),
        patched(main, "_get_provider", lambda _provider_id: {
            **PROVIDERS[0], "in_network": True,
        }),
        patched(main, "_get_available_slots", lambda _provider_id: [dict(slot)]),
        patched(main, "_get_available_slot", lambda _slot_id, provider_id=None: {
            **slot, "provider_id": provider_id,
        }),
        patched(main, "_run_agent_turn", fail_model),
        patched(main, "_persist_session_state", lambda *_args: None),
        patched(main, "synthesize_speech", lambda _text: None),
    ):
        provider_response = main.agent_message(
            main.MessageRequest(
                session_id=session_id,
                text="Dr. Robert Chen",
                client_timezone="Asia/Calcutta",
            ),
            BackgroundTasks(),
        )
        response = main.agent_message(
            main.MessageRequest(
                session_id=session_id,
                text="I will choose 13th August at 7:30 PM.",
                client_timezone="Asia/Calcutta",
            ),
            BackgroundTasks(),
        )

    assert provider_response.session_state["selected_provider_id"] == 101
    assert response.intent == "booking_request"
    assert response.structured_data["type"] == "book_appointment"
    assert response.structured_data["data"]["status"] == "confirmation_required"
    assert response.session_state["selected_provider_id"] == 101
    assert response.session_state["selected_slot_id"] == 9001
    assert response.session_state["pending_booking"] is True
    assert response.session_state["current_step"] == "confirm"
    assert "7:30 PM" in response.reply_text


def test_explicit_provider_name_in_initial_request_is_respected():
    session_id = "provider-initial-choice"
    save_session_state(AgentSessionState(
        session_id=session_id,
        authenticated=True,
        member_id=17,
        auth_stage="complete",
    ))
    model_tools = [{
        "tool": "find_innetwork_providers",
        "args": {"specialty": "Cardiology", "city": "Phoenix"},
        "result": PROVIDERS,
    }, {
        "tool": "get_available_slots",
        "args": {"provider_id": 101},
        "result": {"status": "provider_selection_required"},
    }]

    with (
        patched(main, "_get_or_create_db_session", lambda _sid: 1),
        patched(main, "_run_agent_turn", lambda *_args, **_kwargs: (
            "I will use Robert Chen.", model_tools, {"llm_ms": 1.0, "tool_ms": 0.0}
        )),
        patched(main, "_get_provider", lambda _provider_id: {
            **PROVIDERS[0], "in_network": True,
        }),
        patched(main, "_get_available_slots", lambda _provider_id: [{
            "slot_id": 9001,
            "datetime": "2026-08-13T09:00:00Z",
            "datetime_display": "Thu Aug 13 at 9 AM",
        }]),
        patched(main, "_persist_session_state", lambda *_args: None),
        patched(main, "synthesize_speech", lambda _text: None),
    ):
        response = main.agent_message(
            main.MessageRequest(
                session_id=session_id,
                text="Can you book an appointment with Dr. Robert Chen?",
            ),
            BackgroundTasks(),
        )

    assert response.intent == "slot_search", response
    assert response.structured_data["type"] == "get_available_slots", response.structured_data
    assert response.session_state["selected_provider_name"] == "Dr. Robert Chen", response.session_state


def run_all() -> int:
    tests = [
        test_provider_choice_requires_name_or_ordinal,
        test_provider_search_never_auto_selects_even_one_result,
        test_agent_tools_block_model_side_provider_advance,
        test_message_replaces_model_auto_progression_with_provider_prompt,
        test_explicit_typed_provider_name_advances_to_slots,
        test_explicit_spoken_time_keeps_selected_provider_and_stages_booking,
        test_explicit_provider_name_in_initial_request_is_respected,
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
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(run_all())
