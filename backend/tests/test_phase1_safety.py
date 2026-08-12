"""Plain-stdlib Phase 1 safety tests.

Run with:
    python tests/test_phase1_safety.py
"""

from __future__ import annotations

import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

from fastapi import BackgroundTasks
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import agent
import logger
import main
from booking_guard import (
    BookingConfirmationRequired,
    confirm_pending_booking,
    execute_confirmed_booking,
    is_explicit_booking_confirmation,
    is_first_slot_selection_request,
    register_pending_booking,
    reset_pending_bookings_for_tests,
)
from privacy import REDACTED_VERIFICATION_INPUT, redact_sensitive_user_text, sanitize_log_payload
from safety import detect_emergency
from session_state import (
    AgentSessionState,
    reset_session_states_for_tests,
    save_session_state,
)
from tools import book_appointment


@contextmanager
def patched(obj, name, value):
    original = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, original)


def assert_raises(expected_exception, function, *args, **kwargs):
    try:
        function(*args, **kwargs)
    except expected_exception:
        return
    raise AssertionError(f"Expected {expected_exception.__name__} to be raised")


def reset_state():
    reset_pending_bookings_for_tests()
    reset_session_states_for_tests()
    main._db_session_pk.clear()
    main._session_member_id.clear()
    main._auth_stage.clear()


def test_emergency_detector_is_deterministic():
    result = detect_emergency("I have chest pain and cannot breathe")
    assert result == {
        "is_emergency": True,
        "matched_phrase": "chest pain",
        "severity": "emergency",
    }
    assert detect_emergency("My chest MRI was normal")["is_emergency"] is False


def test_privacy_redacts_auth_input_but_keeps_normal_costs():
    assert redact_sensitive_user_text("My last four SSN digits are 4002") == REDACTED_VERIFICATION_INPUT
    assert redact_sensitive_user_text("My last four digits are 4002") == REDACTED_VERIFICATION_INPUT
    assert redact_sensitive_user_text("1959", auth_stage="awaiting_birth_year") == REDACTED_VERIFICATION_INPUT
    assert redact_sensitive_user_text("I was born in 1959", auth_stage="awaiting_birth_year") == REDACTED_VERIFICATION_INPUT
    assert redact_sensitive_user_text("My MRI cost was $1200") == "My MRI cost was $1200"

    payload = sanitize_log_payload(
        {
            "role": "user",
            "content": "My last four SSN digits are 4002",
            "args": {
                "last4_ssn_spoken": "4002",
                "birth_year_spoken": "1959",
            },
        },
        auth_stage="awaiting_ssn",
    )
    serialized = str(payload)
    assert "4002" not in serialized
    assert "1959" not in serialized
    assert payload["content"] == REDACTED_VERIFICATION_INPUT
    embedded = sanitize_log_payload({"summary": "{'birth_year_spoken': '1959'}"})
    assert "1959" not in str(embedded)


def test_session_transcript_redacts_user_and_tool_auth_values():
    class FakeTable:
        def __init__(self, owner):
            self.owner = owner
            self.mode = "select"

        def select(self, *_args):
            self.mode = "select"
            return self

        def update(self, payload):
            self.mode = "update"
            self.owner.updated = payload
            return self

        def eq(self, *_args):
            return self

        def execute(self):
            if self.mode == "select":
                return SimpleNamespace(data=[{"transcript_json": self.owner.transcript}])
            return SimpleNamespace(data=[{}])

    class FakeSupabase:
        def __init__(self, transcript=None):
            self.transcript = transcript or []
            self.updated = None

        def table(self, _name):
            return FakeTable(self)

    fake = FakeSupabase()
    # Patch only for the persistence call so this test never contacts Supabase.
    original = main._supabase
    main._supabase = fake
    try:
        main._append_to_transcript(
            1,
            "My last four SSN digits are 4002",
            "Thanks. What year were you born?",
            [
                {
                    "tool": "authenticate_member",
                    "args": {
                        "last4_ssn_spoken": "4002",
                        "birth_year_spoken": "1959",
                    },
                }
            ],
            auth_stage="awaiting_ssn",
        )
    finally:
        main._supabase = original

    serialized = str(fake.updated)
    assert "4002" not in serialized
    assert "1959" not in serialized
    assert fake.updated["transcript_json"][0]["sensitive"] is True
    assert fake.updated["transcript_json"][0]["content"] == REDACTED_VERIFICATION_INPUT

    legacy = FakeSupabase([
        {"role": "user", "content": "My last four digits are 4002"},
        {"role": "tools", "calls": [{"args": {"birth_year_spoken": "1959"}}]},
    ])
    main._supabase = legacy
    try:
        main._append_to_transcript(
            1,
            "A normal benefits question",
            "Here is the answer.",
            [],
            auth_stage="complete",
        )
    finally:
        main._supabase = original
    assert "4002" not in str(legacy.updated)
    assert "1959" not in str(legacy.updated)


def test_session_log_redacts_auth_values():
    with tempfile.TemporaryDirectory() as temp_dir:
        log_path = Path(temp_dir) / "session.log"
        original_get_path = logger.get_session_log_path
        logger.get_session_log_path = lambda _session_id: str(log_path)
        try:
            logger.write_session_turn_log(
                session_id="privacy-test",
                user_prompt="My last four SSN digits are 4002",
                reply_text="Thanks. What year were you born?",
                db_session_ms=1.0,
                agent_turn_ms=2.0,
                transcript_ms=0.0,
                total_duration_ms=3.0,
                tools_called=[
                    {
                        "tool_name": "authenticate_member",
                        "duration_ms": 1.0,
                        "success": True,
                        "args": {
                            "last4_ssn_spoken": "4002",
                            "birth_year_spoken": "1959",
                        },
                        "result_summary": {},
                    }
                ],
                auth_stage="awaiting_ssn",
            )
        finally:
            logger.get_session_log_path = original_get_path
        contents = log_path.read_text(encoding="utf-8")
        assert "4002" not in contents
        assert "1959" not in contents
        assert REDACTED_VERIFICATION_INPUT in contents


def test_booking_low_level_function_requires_authorization():
    assert_raises(BookingConfirmationRequired, book_appointment, 1, 1, 1, "CPT-99213")


def test_booking_guard_requires_pending_and_explicit_confirmation():
    calls = []

    def fake_book(member_id, provider_id, slot_id, procedure_code):
        calls.append((member_id, provider_id, slot_id, procedure_code))
        return {"status": "scheduled", "appointment_id": 42}

    assert_raises(BookingConfirmationRequired, execute_confirmed_booking, "missing", fake_book)
    register_pending_booking("booking-test", 1, 2, 3, "CPT-99213")
    assert_raises(BookingConfirmationRequired, execute_confirmed_booking, "booking-test", fake_book)
    assert is_explicit_booking_confirmation("Yes, confirm it.") is True
    assert is_explicit_booking_confirmation("Yes, confirm that appointment.") is True
    assert is_explicit_booking_confirmation("first slot") is False
    assert is_first_slot_selection_request("Give me the first available slot") is True
    assert is_first_slot_selection_request("What appointment slots are open?") is False
    confirm_pending_booking("booking-test")
    result = execute_confirmed_booking("booking-test", fake_book)
    assert result["appointment_id"] == 42
    assert calls == [(1, 2, 3, "CPT-99213")]


def test_agent_tool_attempt_only_creates_pending_booking():
    save_session_state(AgentSessionState(
        session_id="agent-booking-test",
        authenticated=True,
        member_id=1,
        selected_provider_id=2,
        selected_provider_name="Dr. Test",
        current_step="pick_time",
    ))
    token = logger.active_session_id.set("agent-booking-test")
    try:
        result = agent.book_appointment.invoke(
            {
                "member_id": 1,
                "provider_id": 2,
                "slot_id": 3,
                "procedure_code": "CPT-99213",
            }
        )
    finally:
        logger.active_session_id.reset(token)

    assert result["status"] == "confirmation_required"
    assert result["booked"] is False


def test_agent_message_emergency_bypasses_session_and_agent():
    with patched(main, "_get_or_create_db_session", lambda _sid: (_ for _ in ()).throw(AssertionError("DB session should not be created"))), patched(main, "_run_agent_turn", lambda *_args: (_ for _ in ()).throw(AssertionError("agent should not run"))):
        response = main.agent_message(
            main.MessageRequest(session_id="emergency-test", text="I have chest pain and can't breathe"),
            BackgroundTasks(),
        )

    assert response.intent == "emergency"
    assert response.structured_data == {"type": "emergency", "data": {"action": "call_911"}}
    assert "911" in response.reply_text


def test_confirmed_booking_endpoint_calls_booking_once():
    register_pending_booking("api-booking-test", 1, 2, 3, "CPT-99213")
    save_session_state(
        AgentSessionState(
            session_id="api-booking-test",
            authenticated=True,
            member_id=1,
            auth_stage="complete",
            current_step="confirm",
        )
    )
    called = []

    def fake_book(member_id, provider_id, slot_id, procedure_code):
        called.append((member_id, provider_id, slot_id, procedure_code))
        return {
            "appointment_id": 99,
            "status": "scheduled",
            "confirmation_details": {
                "provider_name": "Dr. Test",
                "datetime": "2026-08-12T09:00:00Z",
            },
        }

    original_get = main._get_or_create_db_session
    original_book = main._book_appointment
    original_tts = main.synthesize_speech
    original_persist = main._persist_session_state
    main._get_or_create_db_session = lambda _sid: 1
    main._book_appointment = fake_book
    main.synthesize_speech = lambda _text: None
    main._persist_session_state = lambda *_args: None
    try:
        response = main.agent_message(
            main.MessageRequest(session_id="api-booking-test", text="Yes, confirm it."),
            BackgroundTasks(),
        )
    finally:
        main._get_or_create_db_session = original_get
        main._book_appointment = original_book
        main.synthesize_speech = original_tts
        main._persist_session_state = original_persist

    assert response.intent == "booking_confirmation"
    assert response.structured_data["data"]["status"] == "scheduled"
    assert called == [(1, 2, 3, "CPT-99213")]
    assert "for Wed Aug 12 at 9 AM" in response.reply_text
    assert "09:00:00" not in response.reply_text


def test_stream_endpoint_uses_three_value_agent_result():
    save_session_state(AgentSessionState(
        session_id="stream-test",
        authenticated=True,
        member_id=17,
        auth_stage="complete",
    ))
    original_get = main._get_or_create_db_session
    original_run = main._run_agent_turn
    original_persist = main._persist_session_state
    main._get_or_create_db_session = lambda _sid: 1
    main._run_agent_turn = lambda *_args, **_kwargs: ("streamed reply", [], {"llm_ms": 0.0, "tool_ms": 0.0})
    main._persist_session_state = lambda *_args: None
    try:
        response = TestClient(main.app).post(
            "/agent/stream",
            json={"session_id": "stream-test", "text": "Tell me about my benefits"},
        )
    finally:
        main._get_or_create_db_session = original_get
        main._run_agent_turn = original_run
        main._persist_session_state = original_persist

    assert response.status_code == 200
    assert '"content": "streamed reply"' in response.text
    assert "data: [DONE]" in response.text


def test_stream_confirmation_uses_deterministic_booking_gate():
    register_pending_booking("stream-booking-test", 1, 2, 3, "CPT-99213")
    save_session_state(
        AgentSessionState(
            session_id="stream-booking-test",
            authenticated=True,
            member_id=1,
            auth_stage="complete",
            current_step="confirm",
        )
    )
    called = []

    def fake_book(member_id, provider_id, slot_id, procedure_code):
        called.append((member_id, provider_id, slot_id, procedure_code))
        return {
            "appointment_id": 100,
            "status": "scheduled",
            "confirmation_details": {
                "provider_name": "Dr. Stream",
                "datetime": "2026-08-12T09:00:00Z",
            },
        }

    original_get = main._get_or_create_db_session
    original_book = main._book_appointment
    original_persist = main._persist_session_state
    main._get_or_create_db_session = lambda _sid: 1
    main._book_appointment = fake_book
    main._persist_session_state = lambda *_args: None
    try:
        response = TestClient(main.app).post(
            "/agent/stream",
            json={
                "session_id": "stream-booking-test",
                "text": "Yes, confirm that appointment.",
            },
        )
    finally:
        main._get_or_create_db_session = original_get
        main._book_appointment = original_book
        main._persist_session_state = original_persist

    assert response.status_code == 200
    assert "confirmed" in response.text.lower()
    assert '"content": "Your appointment is confirmed with Dr. Stream for Wed Aug 12 at 9 AM.' in response.text
    assert called == [(1, 2, 3, "CPT-99213")]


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
    sys.exit(run_all())
