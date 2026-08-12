"""Deterministic greeting and authentication fast-path tests."""

from __future__ import annotations

import sys
import time
import base64
import os
from fastapi.testclient import TestClient
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import agent  # noqa: E402
import main  # noqa: E402
import tts  # noqa: E402
from session_state import (  # noqa: E402
    AgentSessionState,
    clear_session_state,
    reset_session_states_for_tests,
)
from intent_router import is_simple_greeting  # noqa: E402


def test_simple_greetings_are_narrow_and_case_insensitive():
    for phrase in (
        "hi",
        "Hello!!!",
        "  HEY  ",
        "good   morning.",
        "Good-afternoon!",
        "good evening?",
        "Hi there",
    ):
        assert is_simple_greeting(phrase) is True
    assert is_simple_greeting("hii") is True
    assert is_simple_greeting("hi, is my MRI covered?") is False
    assert is_simple_greeting("Hello, I need a cardiologist.") is False
    assert is_simple_greeting("Hey, my chest hurts.") is False


def test_greeting_response_does_not_call_external_services():
    session_id = "fast-greeting-test"
    reset_session_states_for_tests()
    clear_session_state(session_id)

    started = time.perf_counter()
    response = main._fast_greeting_response(
        main.MessageRequest(session_id=session_id, text="hii"),
        "turn-fast-greeting",
        started,
    )

    assert response.intent == "auth"
    assert response.rag_used is False
    assert response.audio_content is None
    assert response.reply_text == main.INITIAL_GREETING_AUTH_PROMPT
    assert response.session_state["current_intent"] == "auth"
    assert response.session_state["current_step"] == "verify"
    assert response.session_state["authenticated"] is False
    assert response.timing["llm_ms"] == 0.0
    assert response.timing["tool_ms"] == 0.0
    assert response.timing["tts_ms"] == 0.0


def test_greeting_http_route_makes_no_llm_rag_or_healthcare_calls():
    session_id = "fast-greeting-http-test"
    reset_session_states_for_tests()
    clear_session_state(session_id)
    calls = []

    def fail_if_called(*_args, **_kwargs):
        calls.append(True)
        raise AssertionError("external greeting work should not run")

    originals = {
        name: getattr(main, name)
        for name in (
            "_get_or_create_db_session",
            "_run_agent_turn",
            "classify_rag_need",
            "_run_direct_rag_turn",
            "_authenticate_member",
            "_check_coverage",
            "synthesize_speech",
        )
    }
    try:
        for name in originals:
            setattr(main, name, fail_if_called)
        response = main.agent_message(
            main.MessageRequest(session_id=session_id, text="Hi"),
            main.BackgroundTasks(),
        )
    finally:
        for name, original in originals.items():
            setattr(main, name, original)

    assert calls == []
    assert response.intent == "auth"
    assert response.rag_used is False
    assert response.timing["llm_ms"] == 0.0
    assert response.timing["tool_ms"] == 0.0
    assert response.session_state["authenticated"] is False
    assert response.session_state["current_step"] == "verify"


def test_emergency_detection_precedes_greeting_fast_path():
    original_fast_path = main._fast_greeting_response
    main._fast_greeting_response = lambda *_args, **_kwargs: (_ for _ in ()).throw(
        AssertionError("emergency must not use greeting fast path")
    )
    try:
        response = main.agent_message(
            main.MessageRequest(
                session_id="fast-emergency-test",
                text="Hi, I have severe chest pain",
            ),
            main.BackgroundTasks(),
        )
    finally:
        main._fast_greeting_response = original_fast_path

    assert response.intent == "emergency"
    assert response.safety_flags == ["emergency_detected"]
    assert response.rag_used is False


def test_compound_request_does_not_use_greeting_route():
    assert is_simple_greeting("Hi, is MRI covered?") is False
    called = []
    original_fast_path = main._fast_greeting_response
    original_session = main._get_or_create_db_session
    main._fast_greeting_response = lambda *_args, **_kwargs: called.append(True)
    main._get_or_create_db_session = lambda _session_id: (_ for _ in ()).throw(
        AssertionError("compound request reached normal route")
    )
    try:
        try:
            main.agent_message(
                main.MessageRequest(
                    session_id="fast-compound-test",
                    text="Hi, is MRI covered?",
                ),
                main.BackgroundTasks(),
            )
        except AssertionError as exc:
            assert "normal route" in str(exc)
        else:
            raise AssertionError("compound request unexpectedly completed on fast path")
    finally:
        main._fast_greeting_response = original_fast_path
        main._get_or_create_db_session = original_session
    assert called == []


def test_authentication_digits_and_birth_year_avoid_model_calls():
    session_id = "fast-auth-test"
    reset_session_states_for_tests()
    clear_session_state(session_id)
    state = AgentSessionState(session_id=session_id)

    first_reply, first_tools, next_state, first_tool_ms = main._deterministic_auth_turn(
        session_id,
        "My last four are 4002",
        state,
    )
    assert first_tools == []
    assert first_tool_ms == 0.0
    assert "year" in first_reply.lower()
    assert next_state.auth_stage == "awaiting_birth_year"

    original_authenticate = main._authenticate_member
    main._authenticate_member = lambda *_args: {
        "authenticated": True,
        "member_id": "7",
        "name": "Alice Carter",
        "plan_name": "UHC Navigate Gold",
        "locked": False,
    }
    try:
        second_reply, second_tools, final_state, second_tool_ms = main._deterministic_auth_turn(
            session_id,
            "1959",
            next_state,
        )
    finally:
        main._authenticate_member = original_authenticate
        main._pending_auth_ssn.pop(session_id, None)
        main._auth_stage.pop(session_id, None)

    assert second_tools[0]["tool"] == "authenticate_member"
    assert second_tool_ms >= 0.0
    assert "Alice" in second_reply
    assert final_state.auth_stage == "complete"


def test_obvious_post_auth_turns_have_deterministic_boundaries():
    assert main._is_verification_status_question("Am I verified?") is True
    assert main._is_verification_status_question("Can you verify the MRI coverage?") is False

    original_match = main._match_specialist
    main._match_specialist = lambda _text: {
        "specialty": "Orthopedics",
        "is_emergency_flag": False,
    }
    try:
        reply, tools, timing = main._run_deterministic_symptom_turn(
            "fast-symptom-test",
            "My knee hurts when I walk.",
        )
    finally:
        main._match_specialist = original_match

    assert "orthopedic specialist" in reply.lower()
    assert tools[0]["tool"] == "match_specialist"
    assert timing["llm_ms"] == 0.0


def test_deferred_tts_endpoint_returns_google_audio():
    original_tts = main.synthesize_speech
    main.synthesize_speech = lambda _text: b"fake-google-mp3"
    try:
        response = TestClient(main.app).post(
            "/agent/tts",
            json={
                "session_id": "fast-tts-test",
                "turn_id": "turn-fast-tts",
                "text": "Hello from the benefits assistant.",
            },
        )
    finally:
        main.synthesize_speech = original_tts

    assert response.status_code == 200
    payload = response.json()
    assert payload["provider"] == "google_cloud_tts"
    assert payload["audio_content"]
    assert payload["timing"]["tts_ms"] >= 0.0


def test_first_uncached_static_prompt_calls_google_tts_once():
    original_key = os.environ.get("GOOGLE_TTS_API_KEY")
    original_post = tts.requests.post
    calls = []

    class FakeResponse:
        status_code = 200
        text = ""

        def json(self):
            return {"audioContent": base64.b64encode(b"google-mp3").decode("ascii")}

    def fake_post(*args, **kwargs):
        calls.append((args, kwargs))
        return FakeResponse()

    try:
        os.environ["GOOGLE_TTS_API_KEY"] = "test-google-key"
        tts.requests.post = fake_post
        tts.clear_tts_cache()
        audio = tts.synthesize_speech(main.INITIAL_GREETING_AUTH_PROMPT)
        metrics = tts.get_last_tts_metrics()
    finally:
        tts.requests.post = original_post
        tts.clear_tts_cache()
        if original_key is None:
            os.environ.pop("GOOGLE_TTS_API_KEY", None)
        else:
            os.environ["GOOGLE_TTS_API_KEY"] = original_key

    assert audio == b"google-mp3"
    assert len(calls) == 1
    assert calls[0][1]["json"]["voice"]["name"] == "en-US-Chirp3-HD-Sulafat"
    assert metrics["cache_hit"] is False
    assert metrics["cacheable"] is True
    assert metrics["external_api_calls"] == 1
    assert metrics["tts_api_ms"] >= 0.0


def test_second_identical_static_prompt_hits_google_tts_cache():
    original_key = os.environ.get("GOOGLE_TTS_API_KEY")
    original_post = tts.requests.post
    calls = []

    class FakeResponse:
        status_code = 200
        text = ""

        def json(self):
            return {"audioContent": base64.b64encode(b"cached-google-mp3").decode("ascii")}

    def fake_post(*args, **kwargs):
        calls.append((args, kwargs))
        return FakeResponse()

    try:
        os.environ["GOOGLE_TTS_API_KEY"] = "test-google-key"
        tts.requests.post = fake_post
        tts.clear_tts_cache()
        first = tts.synthesize_speech(main.INITIAL_GREETING_AUTH_PROMPT)
        first_metrics = tts.get_last_tts_metrics()
        second = tts.synthesize_speech(main.INITIAL_GREETING_AUTH_PROMPT)
        second_metrics = tts.get_last_tts_metrics()
    finally:
        tts.requests.post = original_post
        tts.clear_tts_cache()
        if original_key is None:
            os.environ.pop("GOOGLE_TTS_API_KEY", None)
        else:
            os.environ["GOOGLE_TTS_API_KEY"] = original_key

    assert first == second == b"cached-google-mp3"
    assert first_metrics["cache_hit"] is False
    assert second_metrics["cache_hit"] is True
    assert second_metrics["tts_api_ms"] == 0.0
    assert second_metrics["external_api_calls"] == 0
    assert len(calls) == 1


def test_personalized_tts_text_is_never_cached():
    original_key = os.environ.get("GOOGLE_TTS_API_KEY")
    original_post = tts.requests.post
    calls = []

    class FakeResponse:
        status_code = 200
        text = ""

        def json(self):
            return {"audioContent": base64.b64encode(b"personalized-mp3").decode("ascii")}

    def fake_post(*args, **kwargs):
        calls.append(True)
        return FakeResponse()

    personalized = "Hi Alice, your MRI is covered under your plan."
    try:
        os.environ["GOOGLE_TTS_API_KEY"] = "test-google-key"
        tts.requests.post = fake_post
        tts.clear_tts_cache()
        tts.synthesize_speech(personalized)
        metrics = tts.get_last_tts_metrics()
        tts.synthesize_speech(personalized)
    finally:
        tts.requests.post = original_post
        tts.clear_tts_cache()
        if original_key is None:
            os.environ.pop("GOOGLE_TTS_API_KEY", None)
        else:
            os.environ["GOOGLE_TTS_API_KEY"] = original_key

    assert len(calls) == 2
    assert metrics["cacheable"] is False
    assert metrics["cache_hit"] is False


def test_postauth_graph_cannot_restart_verification():
    assert agent.authenticate_member in agent.PREAUTH_TOOLS
    assert agent.authenticate_member not in agent.POSTAUTH_TOOLS
    assert "already verified" in agent.SYSTEM_PROMPT.lower()
    guarded = main._guard_post_auth_reply(
        "Please provide the last four digits of your Social Security number.",
        "Where can I get my MRI done?",
        "post-auth-guard-test",
    )
    assert "already verified" in guarded.lower()
    assert "last four" not in guarded.lower()


def run_all() -> int:
    tests = [
        test_simple_greetings_are_narrow_and_case_insensitive,
        test_greeting_response_does_not_call_external_services,
        test_greeting_http_route_makes_no_llm_rag_or_healthcare_calls,
        test_emergency_detection_precedes_greeting_fast_path,
        test_compound_request_does_not_use_greeting_route,
        test_authentication_digits_and_birth_year_avoid_model_calls,
        test_obvious_post_auth_turns_have_deterministic_boundaries,
        test_deferred_tts_endpoint_returns_google_audio,
        test_first_uncached_static_prompt_calls_google_tts_once,
        test_second_identical_static_prompt_hits_google_tts_cache,
        test_personalized_tts_text_is_never_cached,
        test_postauth_graph_cannot_restart_verification,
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
