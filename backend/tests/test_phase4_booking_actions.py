"""Local deterministic booking-action tests; no Gemini or Supabase requests."""

from __future__ import annotations

import sys
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import main
from booking_guard import (
    get_pending_booking,
    register_pending_booking,
    reset_pending_bookings_for_tests,
)
from fastapi import HTTPException
from session_state import AgentSessionState, reset_session_states_for_tests, save_session_state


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


def authenticated_state(session_id: str, **changes):
    state = AgentSessionState(
        session_id=session_id,
        authenticated=True,
        member_id=17,
        auth_stage="complete",
        **changes,
    )
    save_session_state(state)
    return state


def test_provider_selection_returns_fresh_slots_without_booking():
    session_id = "phase4-provider"
    authenticated_state(session_id, specialty="Orthopedics", city="Phoenix")
    called = []

    with (
        patched(main, "_get_or_create_db_session", lambda _sid: 1),
        patched(main, "_get_provider", lambda _provider_id: {
            "provider_id": 53,
            "name": "Dr. Sarah Mitchell",
            "specialty": "Orthopedics",
            "city": "Phoenix",
            "address": "1801 N 19th Ave",
            "is_optum": True,
            "in_network": True,
        }),
        patched(main, "_get_available_slots", lambda _provider_id: [{
            "slot_id": 1826,
            "datetime": "2026-08-13T09:00:00Z",
            "datetime_display": "Thu Aug 13 at 9 AM",
        }]),
        patched(main, "_persist_session_state", lambda *_args: None),
        patched(main, "_book_appointment", lambda *_args: called.append(True)),
    ):
        response = main.select_provider_action(
            main.ProviderActionRequest(session_id=session_id, provider_id=53)
        )

    assert called == []
    assert response.structured_data["type"] == "get_available_slots"
    assert response.session_state["selected_provider_id"] == 53
    assert response.session_state["current_step"] == "pick_time"


def test_slot_selection_creates_pending_booking_but_does_not_insert():
    session_id = "phase4-slot"
    authenticated_state(
        session_id,
        selected_provider_id=53,
        selected_provider_name="Dr. Sarah Mitchell",
        procedure_code="CPT-99213",
    )
    called = []

    with (
        patched(main, "_get_or_create_db_session", lambda _sid: 1),
        patched(main, "_get_available_slot", lambda _slot_id, provider_id=None: {
            "slot_id": 1826,
            "provider_id": provider_id,
            "datetime": "2026-08-13T09:00:00Z",
            "datetime_display": "Thu Aug 13 at 9 AM",
            "is_booked": False,
        }),
        patched(main, "_persist_session_state", lambda *_args: None),
        patched(main, "_book_appointment", lambda *_args: called.append(True)),
    ):
        response = main.select_slot_action(
            main.SlotActionRequest(session_id=session_id, slot_id=1826)
        )

    pending = get_pending_booking(session_id)
    assert pending is not None
    assert pending.pending_booking is True
    assert pending.pending_booking_confirmed is False
    assert called == []
    assert response.structured_data["data"]["status"] == "confirmation_required"
    assert response.session_state["current_step"] == "confirm"
    assert "say yes" in response.reply_text.lower()
    assert response.ui_actions == []


def test_slot_selection_uses_client_timezone_for_confirmation_text():
    session_id = "phase4-slot-timezone"
    authenticated_state(
        session_id,
        selected_provider_id=53,
        selected_provider_name="Dr. Robert Chen",
        procedure_code="CPT-99213",
    )

    with (
        patched(main, "_get_or_create_db_session", lambda _sid: 1),
        patched(main, "_get_available_slot", lambda _slot_id, provider_id=None: {
            "slot_id": 1827,
            "provider_id": provider_id,
            "datetime": "2026-08-12T16:00:00Z",
            "datetime_display": "Wed Aug 12 at 4 PM",
            "is_booked": False,
        }),
        patched(main, "_persist_session_state", lambda *_args: None),
    ):
        response = main.select_slot_action(
            main.SlotActionRequest(
                session_id=session_id,
                slot_id=1827,
                client_timezone="Asia/Calcutta",
            )
        )

    assert "Wed Aug 12 at 9:30 PM" in response.reply_text
    assert response.session_state["selected_slot_datetime"] == "2026-08-12T16:00:00Z"


def test_confirm_action_inserts_only_after_deterministic_confirmation():
    session_id = "phase4-confirm"
    authenticated_state(
        session_id,
        selected_provider_id=53,
        selected_provider_name="Dr. Sarah Mitchell",
        procedure_code="CPT-99213",
        pending_booking=True,
        current_step="confirm",
    )
    register_pending_booking(
        session_id, 17, 53, 1826, "CPT-99213", "Dr. Sarah Mitchell", "2026-08-13T09:00:00Z"
    )
    called = []

    def fake_book(member_id, provider_id, slot_id, procedure_code):
        called.append((member_id, provider_id, slot_id, procedure_code))
        return {
            "appointment_id": 9001,
            "member_id": member_id,
            "provider_id": provider_id,
            "slot_id": slot_id,
            "procedure_code": procedure_code,
            "status": "scheduled",
            "confirmation_details": {
                "provider_name": "Dr. Sarah Mitchell",
                "datetime": "2026-08-13T09:00:00Z",
            },
        }

    with (
        patched(main, "_get_or_create_db_session", lambda _sid: 1),
        patched(main, "_persist_session_state", lambda *_args: None),
        patched(main, "_book_appointment", fake_book),
    ):
        response = main.confirm_booking_action(
            main.BookingActionRequest(session_id=session_id)
        )

    assert called == [(17, 53, 1826, "CPT-99213")]
    assert response.structured_data["data"]["status"] == "scheduled"
    assert "Thu Aug 13 at 9 AM" in response.reply_text
    assert "09:00:00" not in response.reply_text
    assert response.session_state["pending_booking"] is False
    assert response.session_state["current_step"] == "complete"
    assert get_pending_booking(session_id) is None


def test_confirm_action_rejects_without_pending_selection():
    session_id = "phase4-no-pending"
    authenticated_state(session_id)
    with patched(main, "_get_or_create_db_session", lambda _sid: 1):
        try:
            main.confirm_booking_action(main.BookingActionRequest(session_id=session_id))
        except HTTPException as exc:
            assert exc.status_code == 409
            assert exc.detail["code"] == "BOOKING_CONFIRMATION_REQUIRED"
        else:
            raise AssertionError("confirmation without a pending booking must fail")


def run_all() -> int:
    tests = [
        test_provider_selection_returns_fresh_slots_without_booking,
        test_slot_selection_creates_pending_booking_but_does_not_insert,
        test_slot_selection_uses_client_timezone_for_confirmation_text,
        test_confirm_action_inserts_only_after_deterministic_confirmation,
        test_confirm_action_rejects_without_pending_selection,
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
