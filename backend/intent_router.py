"""Deterministic first-pass intent routing for the structured workflow.

This module intentionally does not call Gemini. Obvious requests are cheap to
classify locally, and the caller can fall back to the existing agent for the
actual response when no rule is decisive.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from booking_guard import is_explicit_booking_confirmation
from insurance_faq import (
    GENERAL_INSURANCE_FAQ,
    MEMBER_BENEFITS,
    classify_insurance_question,
)
from safety import detect_emergency
from session_state import AgentSessionState


INTENTS = (
    "auth",
    "emergency",
    "symptom_routing",
    "coverage_check",
    "cost_estimate",
    "provider_search",
    "slot_search",
    "booking_request",
    "booking_confirmation",
    "booking_change",
    "live_agent",
    "insurance_explanation",
    GENERAL_INSURANCE_FAQ,
    MEMBER_BENEFITS,
    "general_help",
)


ROUTING_CATEGORIES = {
    GENERAL_INSURANCE_FAQ: "GENERAL_INSURANCE_FAQ",
    MEMBER_BENEFITS: "MEMBER_BENEFITS",
    "coverage_check": "COVERAGE_RAG",
    "cost_estimate": "MEMBER_BENEFITS",
    "insurance_explanation": "COVERAGE_RAG",
    "provider_search": "PROVIDER_SEARCH",
    "slot_search": "APPOINTMENT_AVAILABILITY",
    "booking_request": "BOOK_APPOINTMENT",
    "booking_confirmation": "BOOK_APPOINTMENT",
    "booking_change": "BOOK_APPOINTMENT",
}


@dataclass(frozen=True)
class IntentDecision:
    intent: str
    confidence: float
    deterministic: bool = True
    reason: str = ""

    def as_dict(self) -> dict[str, str | float | bool]:
        return {
            "intent": self.intent,
            "confidence": self.confidence,
            "deterministic": self.deterministic,
            "reason": self.reason,
        }


def _normalize(text: str) -> str:
    normalized = (text or "").lower().replace("\u2019", "'")
    normalized = re.sub(r"[^a-z0-9$% ]", " ", normalized)
    return re.sub(r"\s+", " ", normalized).strip()


_SIMPLE_GREETING_PHRASES = frozenset(
    {
        "hi",
        "hii",
        "hiii",
        "hello",
        "hey",
        "hey there",
        "hi there",
        "hello there",
        "good morning",
        "good afternoon",
        "good evening",
    }
)


def is_simple_greeting(text: str) -> bool:
    """Return true only for a greeting with no substantive request.

    These turns are safe to answer from a template.  Keeping the matcher
    narrow prevents requests such as ``hi, is my MRI covered?`` from skipping
    the normal authentication and benefits workflow.
    """
    return _normalize(text) in _SIMPLE_GREETING_PHRASES


def _has_any(text: str, phrases: tuple[str, ...]) -> bool:
    return any(phrase in text for phrase in phrases)


def _decision(intent: str, confidence: float, reason: str) -> IntentDecision:
    return IntentDecision(intent=intent, confidence=confidence, reason=reason)


def routing_category_for_intent(intent: str, *, rag_used: bool = False) -> str:
    """Return the stable internal category used by development analytics."""
    if rag_used and intent in {
        "coverage_check",
        "cost_estimate",
        "insurance_explanation",
    }:
        return "COVERAGE_RAG"
    return ROUTING_CATEGORIES.get(intent, intent.upper())


def route_intent(text: str, state: AgentSessionState) -> IntentDecision:
    """Route one turn using safety, pending state, and deterministic rules."""
    normalized = _normalize(text)

    if detect_emergency(text)["is_emergency"]:
        return _decision("emergency", 1.0, "emergency phrase")

    if _has_any(
        normalized,
        (
            "representative",
            "live agent",
            "human",
            "talk to someone",
            "talk to a person",
            "i need a person",
            "this isn't helping",
            "this isn t helping",
            "this is not helping",
        ),
    ):
        return _decision("live_agent", 0.99, "human handoff phrase")

    if state.pending_booking and is_explicit_booking_confirmation(text):
        return _decision("booking_confirmation", 1.0, "explicit confirmation with pending booking")

    if state.pending_booking and _has_any(
        normalized,
        ("cancel", "change that time", "different time", "another time", "change appointment"),
    ):
        return _decision("booking_change", 0.99, "pending booking change phrase")

    faq_question = classify_insurance_question(
        text,
        last_concept=getattr(state, "last_insurance_faq_concept", None),
    )
    if faq_question is not None:
        if faq_question.intent == GENERAL_INSURANCE_FAQ:
            return _decision(
                GENERAL_INSURANCE_FAQ,
                0.99,
                "generic insurance terminology question",
            )
        if faq_question.intent == MEMBER_BENEFITS:
            if not state.authenticated:
                return _decision(
                    "auth",
                    1.0,
                    "member-specific insurance question requires authentication",
                )
            return _decision(
                MEMBER_BENEFITS,
                0.99,
                "member-specific insurance benefits question",
            )

    if not state.authenticated:
        return _decision("auth", 1.0, "member is not authenticated")

    if state.pending_procedure_clarification:
        # A new plan-document question supersedes an unanswered procedure
        # clarification.  Otherwise a question such as "do I need a referral"
        # gets trapped in the previous generic-MRI flow and asks for a body
        # part instead of routing to plan knowledge.
        if _has_any(
            normalized,
            (
                "referral",
                "prior authorization",
                "preauthorization",
                "pre authorization",
                "pre auth",
                "excluded",
                "exclusion",
                "network rule",
                "site of service",
                "plan says",
            ),
        ):
            return _decision("insurance_explanation", 0.92, "new plan-knowledge question")
        pending_intent = state.pending_procedure_intent
        if pending_intent not in {"coverage_check", "cost_estimate"}:
            pending_intent = "coverage_check"
        return _decision(pending_intent, 1.0, "pending procedure clarification")

    if _has_any(
        normalized,
        ("out of pocket", "how much", "cost", "price", "copay", "coinsurance", "deductible", "$", "%"),
    ):
        return _decision("cost_estimate", 0.94, "cost-sharing phrase")

    if _has_any(
        normalized,
        (
            "covered",
            "cover",
            "coverage",
            "does my plan cover",
            "insurance cover",
            "prior authorization",
            "preauthorization",
            "pre auth",
        ),
    ):
        return _decision("coverage_check", 0.96, "coverage phrase")

    if _has_any(
        normalized,
        (
            "in network", "in-network", "provider", "providers", "doctor", "doctors",
            "specialist", "cardiologist", "orthopedic", "orthopaedic", "dermatologist",
            "neurologist",
        ),
    ) and _has_any(normalized, ("find", "search", "show", "which", "near", "phoenix", "scottsdale")):
        return _decision("provider_search", 0.95, "provider search phrase")

    if _has_any(normalized, ("book", "schedule an appointment", "make an appointment", "appointment for me")):
        return _decision("booking_request", 0.95, "booking phrase")

    if _has_any(
        normalized,
        (
            "available slot",
            "available time",
            "available appointments",
            "appointment slots",
            "slots available",
            "open slots",
            "openings",
            "appointment times",
            "what times",
            "schedule",
        ),
    ):
        return _decision("slot_search", 0.94, "slot availability phrase")

    if _has_any(
        normalized,
        (
            "knee",
            "hip",
            "back pain",
            "shoulder",
            "rash",
            "pain",
            "hurts",
            "symptom",
            "migraines",
            "headaches",
            "what specialist",
        ),
    ):
        return _decision("symptom_routing", 0.9, "symptom phrase")

    if _has_any(
        normalized,
        ("my plan", "my benefits", "what is my plan", "explain my insurance", "deductible"),
    ):
        return _decision("insurance_explanation", 0.88, "insurance explanation phrase")

    return _decision("general_help", 0.55, "no deterministic rule matched")


def current_step_for_intent(
    intent: str,
    state: AgentSessionState,
) -> str:
    """Map a canonical intent to the progress-step vocabulary."""
    if intent == "emergency":
        return "emergency"
    if not state.authenticated and intent == "auth":
        return "verify"
    if intent in {"coverage_check", "cost_estimate", "insurance_explanation", MEMBER_BENEFITS}:
        return "coverage"
    if intent == GENERAL_INSURANCE_FAQ:
        return "understand_need"
    if intent in {"provider_search", "live_agent"}:
        return "choose_provider" if intent == "provider_search" else "understand_need"
    if intent == "slot_search":
        return "pick_time"
    if intent in {"booking_request", "booking_confirmation", "booking_change"}:
        return "confirm" if intent != "booking_change" else "pick_time"
    if intent == "symptom_routing":
        return "understand_need"
    return "understand_need" if state.authenticated else "verify"
