"""Phase 6 selective-routing tests; no LLM, embedding, or Supabase calls."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag.router import (  # noqa: E402
    MIXED,
    RAG_ONLY,
    STRUCTURED_ONLY,
    classify_rag_need,
)
from session_state import AgentSessionState  # noqa: E402


AUTHENTICATED = {"authenticated": True, "pending_booking": False}


def test_unauthenticated_turn_never_routes_to_rag():
    result = classify_rag_need(
        "What limits apply to physical therapy?",
        {"authenticated": False},
    )

    assert result.use_rag is False
    assert result.mode == STRUCTURED_ONLY
    assert result.reason == "authentication_required"
    assert result.query_hint is None


def test_greeting_and_deductible_stay_on_fast_path():
    greeting = classify_rag_need("Hi", AUTHENTICATED)
    deductible = classify_rag_need(
        "What is my deductible remaining?",
        AgentSessionState(
            session_id="router-deductible",
            authenticated=True,
            current_intent="cost_estimate",
        ),
        current_intent="cost_estimate",
    )

    assert greeting.use_rag is False
    assert greeting.reason == "no_plan_knowledge_trigger"
    assert deductible.use_rag is False
    assert deductible.reason == "structured_cost_fast_path"


def test_provider_slot_and_booking_turns_never_use_rag():
    cases = (
        ("Find an in-network orthopedic doctor in Phoenix", "provider_search"),
        ("Show me available appointment slots", "slot_search"),
        ("Use the first doctor", "booking_request"),
        ("9 AM works", "booking_confirmation"),
        ("Confirm the appointment", "booking_confirmation"),
        ("Cancel", "booking_change"),
    )

    for text, intent in cases:
        result = classify_rag_need(text, AUTHENTICATED, current_intent=intent)
        assert result.use_rag is False, (text, result)
        assert result.mode == STRUCTURED_ONLY
        assert result.reason.endswith("_fast_path")


def test_plan_limitation_question_uses_rag_only():
    result = classify_rag_need(
        "How many physical therapy visits do I get under my plan?",
        AUTHENTICATED,
    )

    assert result.use_rag is True
    assert result.mode == RAG_ONLY
    assert result.reason == "plan_limitations"
    assert result.query_hint == "physical therapy annual visit limits"
    assert "limits" in result.triggers


def test_referral_and_facility_questions_use_plan_knowledge():
    referral = classify_rag_need(
        "What does my plan say about referrals?",
        AUTHENTICATED,
    )
    facility = classify_rag_need(
        "Are there restrictions on MRI facilities?",
        AUTHENTICATED,
    )

    assert referral.use_rag is True
    assert referral.mode == RAG_ONLY
    assert referral.reason == "referral_rules"
    assert facility.use_rag is True
    assert facility.mode == RAG_ONLY
    assert facility.reason == "plan_restrictions"
    assert "facility" in facility.query_hint


def test_structured_coverage_and_plan_restriction_is_mixed():
    result = classify_rag_need(
        "Is my knee MRI covered, and are there restrictions on MRI facilities?",
        AUTHENTICATED,
        current_intent="coverage_check",
    )

    assert result.use_rag is True
    assert result.mode == MIXED
    assert result.reason == "mixed_structured_and_plan_knowledge"
    assert "coverage_check" in result.structured_signals
    assert "restrictions" in result.triggers


def test_structured_coverage_without_plan_knowledge_stays_fast():
    result = classify_rag_need(
        "Is my knee MRI covered?",
        AUTHENTICATED,
        current_intent="coverage_check",
    )

    assert result.use_rag is False
    assert result.mode == STRUCTURED_ONLY
    assert result.reason == "structured_coverage_fast_path"


def test_financial_definition_does_not_trigger_plan_document_retrieval():
    result = classify_rag_need(
        "What does coinsurance mean?",
        AUTHENTICATED,
        current_intent="insurance_explanation",
    )

    assert result.use_rag is False
    assert result.mode == STRUCTURED_ONLY
    assert result.reason == "structured_cost_fast_path"


def test_emergency_precedes_any_plan_knowledge_trigger():
    result = classify_rag_need(
        "I have chest pain and need to know the emergency referral requirements",
        AUTHENTICATED,
    )

    assert result.use_rag is False
    assert result.reason == "emergency_safety"


def run_all() -> int:
    tests = [
        value
        for name, value in globals().items()
        if name.startswith("test_") and callable(value)
    ]
    failures = []
    for test in tests:
        try:
            test()
        except Exception as exc:
            failures.append((test.__name__, exc))
            print(f"[FAIL] {test.__name__}: {exc}")
        else:
            print(f"[PASS] {test.__name__}")
    print(f"{len(tests) - len(failures)} passed | {len(failures)} failed | {len(tests)} total")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(run_all())
