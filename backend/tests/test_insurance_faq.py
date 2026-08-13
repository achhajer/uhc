"""Focused tests for generic insurance terminology and member escalation."""

from __future__ import annotations

import sys
import json
from contextlib import contextmanager
from pathlib import Path

from fastapi import BackgroundTasks
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import main  # noqa: E402
from insurance_faq import (  # noqa: E402
    FAQ_KNOWLEDGE_BASE,
    GENERAL_INSURANCE_FAQ,
    MEMBER_BENEFITS,
    answer_general_insurance_question,
    classify_insurance_question,
)
from intent_router import route_intent  # noqa: E402
from rag.router import STRUCTURED_ONLY, classify_rag_need  # noqa: E402
from session_state import AgentSessionState, reset_session_states_for_tests, save_session_state  # noqa: E402


@contextmanager
def patched(obj, name, value):
    original = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, original)


def reset_state() -> None:
    reset_session_states_for_tests()
    main._db_session_pk.clear()
    main._session_member_id.clear()
    main._auth_stage.clear()
    main._persisted_state_fingerprints.clear()


def _profile() -> dict:
    return {
        "member_id": 17,
        "name": "Test Member",
        "plan_id": 3,
        "plan_name": "Choice Plus Silver",
        "effective_date": "2026-01-01",
        "termination_date": None,
        "is_active": True,
        "deductible_total": 2000.0,
        "deductible_met": 750.0,
        "deductible_remaining": 1250.0,
        "oop_max": 5500.0,
        "oop_met": 1200.0,
        "oop_remaining": 4300.0,
        "default_coinsurance_pct": 20.0,
        "specialist_copay": 45.0,
        "pcp_copay": 25.0,
    }


def _message(session_id: str, text: str):
    return main.agent_message(
        main.MessageRequest(session_id=session_id, text=text),
        BackgroundTasks(),
    )


def _fast_path_patches():
    """Patch persistence and fail if a generic turn reaches model/RAG code."""
    def unexpected(*_args, **_kwargs):
        raise AssertionError("generic FAQ should not call member/model/RAG work")

    return (
        patched(main, "_get_or_create_db_session", lambda _sid: 1),
        patched(main, "_persist_session_state", lambda *_args: None),
        patched(main, "synthesize_speech", lambda _text: None),
        patched(main, "_run_agent_turn", unexpected),
        patched(main, "_run_direct_rag_turn", unexpected),
        patched(main, "_get_member_profile", unexpected),
    )


def _enter_all(contexts):
    for context in contexts:
        context.__enter__()


def _exit_all(contexts):
    for context in reversed(contexts):
        context.__exit__(None, None, None)


def test_knowledge_base_contains_required_terminology():
    required = {
        "copay", "deductible", "coinsurance", "premium", "out_of_pocket_maximum",
        "in_network", "out_of_network", "provider_network", "covered_service",
        "excluded_service", "prior_authorization", "referral", "claim", "eob",
        "medical_necessity", "preventive_care", "primary_care_physician", "specialist",
        "hmo", "ppo", "pos_plan", "epo", "formulary", "prescription_drug_tier",
        "allowed_amount", "balance_billing", "member_responsibility", "dependent",
        "policyholder", "benefit", "eligibility", "effective_date", "termination_date",
    }
    assert required <= set(FAQ_KNOWLEDGE_BASE)


def test_generic_questions_and_stt_variants_use_local_faq():
    cases = {
        "What is copay?": "copay",
        "What is a deductable?": "deductible",
        "What is coin insurance?": "coinsurance",
        "What does in-network mean?": "in_network",
        "What is an E O B?": "eob",
        "What is an E.O.B.?": "eob",
        "What is prior auth?": "prior_authorization",
    }
    for text, concept in cases.items():
        question = classify_insurance_question(text)
        assert question is not None
        assert question.intent == GENERAL_INSURANCE_FAQ
        assert question.concept == concept

    comparison = classify_insurance_question("What's the difference between copay and coinsurance?")
    assert comparison is not None
    assert comparison.intent == GENERAL_INSURANCE_FAQ
    assert set(comparison.comparison) == {"copay", "coinsurance"}
    assert "fixed dollar amount" in answer_general_insurance_question(comparison)

    coinsurance = classify_insurance_question(
        "Explain coinsurance like I'm new to insurance."
    )
    assert coinsurance is not None
    assert coinsurance.intent == GENERAL_INSURANCE_FAQ
    assert "percentage" in answer_general_insurance_question(coinsurance)

    for text, expected in (
        ("What's the difference between deductible and out-of-pocket maximum?", "deductible"),
        ("What's the difference between HMO and PPO?", "HMO"),
    ):
        comparison = classify_insurance_question(text)
        assert comparison is not None
        assert comparison.intent == GENERAL_INSURANCE_FAQ
        assert expected in answer_general_insurance_question(comparison)


def test_personal_and_hybrid_questions_escalate_to_member_benefits():
    authenticated = AgentSessionState(
        session_id="faq-routing",
        authenticated=True,
        member_id=17,
        auth_stage="complete",
    )
    assert route_intent("What is my deductible?", authenticated).intent == MEMBER_BENEFITS
    assert route_intent(
        "How much deductible do I have left?", authenticated
    ).intent == MEMBER_BENEFITS
    assert route_intent(
        "What is a deductible and how much do I have remaining?", authenticated
    ).intent == MEMBER_BENEFITS

    unauthenticated = AgentSessionState(session_id="faq-auth")
    assert route_intent("What is a deductible?", unauthenticated).intent == GENERAL_INSURANCE_FAQ
    assert route_intent("What is my deductible?", unauthenticated).intent == "auth"


def test_generic_message_does_not_call_member_tool_or_rag():
    reset_state()
    session_id = "faq-generic-message"
    save_session_state(AgentSessionState(session_id=session_id))
    contexts = list(_fast_path_patches())
    _enter_all(contexts)
    try:
        response = _message(session_id, "What is a deductible?")
    finally:
        _exit_all(contexts)

    assert response.intent == GENERAL_INSURANCE_FAQ
    assert response.rag_used is False
    assert response.structured_data is None
    assert "amount you generally pay" in response.reply_text
    assert response.session_state["current_intent"] == GENERAL_INSURANCE_FAQ
    assert response.session_state["authenticated"] is False


def test_stream_endpoint_uses_the_same_faq_branch():
    reset_state()
    session_id = "faq-stream"
    save_session_state(AgentSessionState(session_id=session_id))

    def unexpected(*_args, **_kwargs):
        raise AssertionError("stream FAQ should not call model, RAG, or member tools")

    contexts = [
        patched(main, "_get_or_create_db_session", lambda _sid: 1),
        patched(main, "_persist_session_state", lambda *_args: None),
        patched(main, "_append_to_transcript", lambda *_args, **_kwargs: None),
        patched(main, "synthesize_speech", lambda _text: None),
        patched(main, "get_tts_mode", lambda: "batch"),
        patched(main, "_run_agent_turn", unexpected),
        patched(main, "_run_direct_rag_turn", unexpected),
        patched(main, "_get_member_profile", unexpected),
    ]
    _enter_all(contexts)
    try:
        response = TestClient(main.app).post(
            "/agent/stream",
            json={
                "session_id": session_id,
                "text": "What is an E O B?",
                "client_input_mode": "typed",
            },
        )
    finally:
        _exit_all(contexts)

    assert response.status_code == 200
    assert "An Explanation of Benefits" in response.text
    metadata_line = next(
        line[6:]
        for line in response.text.splitlines()
        if line.startswith("data: ") and '"type": "metadata"' in line
    )
    assert json.loads(metadata_line)["intent"] == GENERAL_INSURANCE_FAQ


def test_member_message_uses_existing_profile_and_returns_authoritative_value():
    reset_state()
    session_id = "faq-member-message"
    save_session_state(
        AgentSessionState(
            session_id=session_id,
            authenticated=True,
            member_id=17,
            auth_stage="complete",
        )
    )
    calls: list[int] = []

    def profile_lookup(member_id: int):
        calls.append(member_id)
        return _profile()

    def unexpected(*_args, **_kwargs):
        raise AssertionError("member FAQ should not use model or plan RAG")

    contexts = [
        patched(main, "_get_or_create_db_session", lambda _sid: 1),
        patched(main, "_persist_session_state", lambda *_args: None),
        patched(main, "synthesize_speech", lambda _text: None),
        patched(main, "_get_member_profile", profile_lookup),
        patched(main, "_run_agent_turn", unexpected),
        patched(main, "_run_direct_rag_turn", unexpected),
    ]
    _enter_all(contexts)
    try:
        response = _message(session_id, "What is my deductible?")
        specialist = _message(session_id, "What is my copay for a specialist?")
    finally:
        _exit_all(contexts)

    assert response.intent == MEMBER_BENEFITS
    assert response.rag_used is False
    assert "$2,000" in response.reply_text
    assert "$1,250" in response.reply_text
    assert "$45" in specialist.reply_text
    assert response.session_state["current_step"] == "coverage"
    assert calls == [17, 17]


def test_hybrid_and_follow_up_questions_keep_definition_and_member_lookup():
    reset_state()
    session_id = "faq-hybrid-follow-up"
    save_session_state(
        AgentSessionState(
            session_id=session_id,
            authenticated=True,
            member_id=17,
            auth_stage="complete",
        )
    )
    calls: list[int] = []

    def profile_lookup(member_id: int):
        calls.append(member_id)
        return _profile()

    def unexpected(*_args, **_kwargs):
        raise AssertionError("FAQ follow-up should not use model or plan RAG")

    contexts = [
        patched(main, "_get_or_create_db_session", lambda _sid: 1),
        patched(main, "_persist_session_state", lambda *_args: None),
        patched(main, "synthesize_speech", lambda _text: None),
        patched(main, "_get_member_profile", profile_lookup),
        patched(main, "_run_agent_turn", unexpected),
        patched(main, "_run_direct_rag_turn", unexpected),
    ]
    _enter_all(contexts)
    try:
        first = _message(session_id, "What is a deductible?")
        second = _message(session_id, "How much is mine?")
        hybrid = _message(
            session_id,
            "What is a deductible and how much do I have remaining?",
        )
    finally:
        _exit_all(contexts)

    assert first.intent == GENERAL_INSURANCE_FAQ
    assert second.intent == MEMBER_BENEFITS
    assert "$1,250" in second.reply_text
    assert "amount you generally pay" in hybrid.reply_text
    assert "$1,250" in hybrid.reply_text
    assert calls == [17, 17]


def test_generic_ppo_question_stays_faq_but_personal_network_question_stays_coverage():
    authenticated = AgentSessionState(
        session_id="faq-network-routing",
        authenticated=True,
        member_id=17,
        auth_stage="complete",
    )
    generic = route_intent("Does a PPO have out-of-network coverage?", authenticated)
    assert generic.intent == GENERAL_INSURANCE_FAQ
    assert classify_rag_need(
        "Does a PPO have out-of-network coverage?",
        authenticated,
        current_intent=generic.intent,
    ).mode == STRUCTURED_ONLY

    personal = route_intent(
        "Does my PPO cover this out-of-network doctor?",
        authenticated,
    )
    assert personal.intent == "coverage_check"
    assert classify_rag_need(
        "Does my PPO cover this out-of-network doctor?",
        authenticated,
        current_intent=personal.intent,
    ).use_rag is True


def run_all() -> int:
    tests = [
        value
        for name, value in globals().items()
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
            print(f"[FAIL] {test.__name__}: {exc!r}")
    print(f"{len(tests) - len(failures)} passed | {len(failures)} failed | {len(tests)} total")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(run_all())
