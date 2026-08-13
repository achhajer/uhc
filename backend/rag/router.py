"""Fast deterministic routing for selective plan-document retrieval.

This module deliberately does not call an LLM, embed a query, or retrieve
anything.  It decides whether a future agent turn needs structured data,
plan-document knowledge, or both, so ordinary voice turns stay on the fast
path.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Mapping

from insurance_faq import GENERAL_INSURANCE_FAQ, MEMBER_BENEFITS
from safety import detect_emergency


STRUCTURED_ONLY = "structured_only"
RAG_ONLY = "rag"
MIXED = "mixed"


_TRANSACTIONAL_INTENTS = frozenset(
    {
        "provider_search",
        "slot_search",
        "booking_request",
        "booking_confirmation",
        "booking_change",
        "live_agent",
        "symptom_routing",
    }
)

_COST_TERMS = (
    "out of pocket",
    "how much",
    "cost",
    "price",
    "copay",
    "coinsurance",
    "deductible",
    "oop",
    "$",
    "%",
)

_COVERAGE_TERMS = (
    "covered",
    "cover",
    "coverage",
    "does my plan cover",
    "does insurance cover",
    "is this covered",
)

_PROVIDER_TERMS = (
    "provider",
    "providers",
    "doctor",
    "doctors",
    "specialist",
    "cardiologist",
    "orthopedic",
    "orthopaedic",
    "dermatologist",
    "neurologist",
)

_BOOKING_TERMS = (
    "book",
    "schedule",
    "appointment",
    "slot",
    "opening",
    "confirm",
    "cancel",
    "change that time",
    "another time",
)

# Specific, plan-document-oriented triggers.  These are intentionally more
# precise than generic words such as "plan" or "requirement" so provider and
# booking requests do not accidentally incur RAG latency.
_TRIGGER_PATTERNS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    (
        "limits",
        "plan_limitations",
        (
            r"\blimit(?:s|ation|ations)?\b",
            r"\bmaximum visits?\b",
            r"\bvisit limit\b",
            r"\bannual visits?\b",
            r"\bvisits? per (?:calendar )?(?:year|benefit year)\b",
            r"\bhow many (?:physical therapy|therapy|rehab|rehabilitation) visits?\b",
            r"\btherapy visits?\b",
            r"\bbenefit limits?\b",
        ),
    ),
    (
        "restrictions",
        "plan_restrictions",
        (
            r"\brestriction(?:s)?\b",
            r"\brestricted\b",
            r"\bcovered only if\b",
            r"\bexception(?:s)?\b",
            r"\brequirement(?:s)?\b",
            r"\bfacility restriction(?:s)?\b",
            r"\bwhere (?:am i|can i) (?:allowed|supposed)\b",
        ),
    ),
    (
        "prior_authorization",
        "prior_authorization",
        (
            r"\bprior authorization\b",
            r"\bpreauthorization\b",
            r"\bpre authorization\b",
            r"\bpre auth\b",
            r"\bapproval requirement\b",
            r"\bapproval required\b",
        ),
    ),
    (
        "referrals",
        "referral_rules",
        (r"\breferral(?:s)?\b", r"\breferral requirement(?:s)?\b"),
    ),
    (
        "network_rules",
        "network_rules",
        (
            r"\bnetwork rule(?:s)?\b",
            r"\bout[- ]of[- ]network\b",
            r"\bin[- ]network restriction(?:s)?\b",
            r"\bnetwork restriction(?:s)?\b",
            r"\bsite of service\b",
            r"\bsite[- ]of[- ]service\b",
            r"\bdesignated site\b",
            r"\bwhich facilities?\b",
            r"\bbenefit document\b",
            r"\bplan says\b",
        ),
    ),
    (
        "exclusions",
        "exclusions",
        (r"\bexcluded\b", r"\bexclusion(?:s)?\b", r"\bcosmetic\b"),
    ),
)


@dataclass(frozen=True)
class RagRoute:
    """Deterministic routing decision for a single authenticated turn."""

    use_rag: bool
    mode: str
    reason: str
    query_hint: str | None = None
    triggers: tuple[str, ...] = ()
    structured_signals: tuple[str, ...] = ()
    deterministic: bool = True

    def as_dict(self) -> dict[str, Any]:
        return {
            "use_rag": self.use_rag,
            "mode": self.mode,
            "reason": self.reason,
            "query_hint": self.query_hint,
            "triggers": list(self.triggers),
            "structured_signals": list(self.structured_signals),
            "deterministic": self.deterministic,
        }


def _normalize(text: str) -> str:
    normalized = (text or "").lower().replace("\u2019", "'")
    normalized = re.sub(r"[^a-z0-9$%\- ]", " ", normalized)
    return re.sub(r"\s+", " ", normalized).strip()


def _state_value(state: Mapping[str, Any] | Any, key: str, default: Any = None) -> Any:
    if isinstance(state, Mapping):
        return state.get(key, default)
    return getattr(state, key, default)


def _matches(normalized: str, patterns: tuple[str, ...]) -> bool:
    return any(
        re.search(pattern if "\\" in pattern else re.escape(pattern), normalized)
        for pattern in patterns
    )


def _trigger_matches(normalized: str) -> list[tuple[str, str]]:
    matches: list[tuple[str, str]] = []
    for trigger, reason, patterns in _TRIGGER_PATTERNS:
        if _matches(normalized, patterns):
            matches.append((trigger, reason))
    return matches


def _query_hint(normalized: str, triggers: list[str]) -> str:
    """Produce a compact retrieval query without another model call."""
    if "limits" in triggers and re.search(
        r"\b(?:physical therapy|therapy|rehab|rehabilitation)\b",
        normalized,
    ):
        return "physical therapy annual visit limits"
    if "prior_authorization" in triggers:
        if "mri" in normalized or "magnetic resonance" in normalized:
            return "MRI prior authorization requirements"
        return "plan prior authorization requirements"
    if "referrals" in triggers:
        return "plan referral requirements"
    if "facilit" in normalized or "site of service" in normalized:
        return "plan site of service and facility restrictions"
    if "network_rules" in triggers:
        return "plan network and out-of-network rules"
    if "exclusions" in triggers:
        return "plan exclusions and covered services"
    return normalized[:240].strip()


def _structured_signals(normalized: str, current_intent: str | None) -> list[str]:
    signals: list[str] = []
    if current_intent in {"coverage_check", "cost_estimate"}:
        signals.append(current_intent)
    if _matches(normalized, _COST_TERMS):
        signals.append("cost")
    if _matches(normalized, _COVERAGE_TERMS):
        signals.append("coverage")
    if _matches(normalized, _PROVIDER_TERMS) and _matches(
        normalized,
        ("find", "search", "show", "which", "near", "in network", "in-network"),
    ):
        signals.append("provider_search")
    if _matches(normalized, _BOOKING_TERMS):
        signals.append("booking")
    # Keep order stable while avoiding duplicate signal labels.
    return list(dict.fromkeys(signals))


def classify_rag_need(
    text: str,
    conversation_state: Mapping[str, Any] | Any,
    current_intent: str | None = None,
) -> RagRoute:
    """Classify whether a turn needs structured data, RAG, or both.

    The default is conservative: missing authentication state means no RAG.
    Provider, slot, booking, handoff, symptom-routing, emergency, and
    authentication turns always remain off the RAG path.  This function only
    returns a route; it never performs embedding or database work.
    """
    normalized = _normalize(text)
    state_intent = _state_value(conversation_state, "current_intent")
    intent = current_intent or state_intent
    authenticated = bool(_state_value(conversation_state, "authenticated", False))
    pending_booking = bool(_state_value(conversation_state, "pending_booking", False))

    if detect_emergency(text)["is_emergency"]:
        return RagRoute(False, STRUCTURED_ONLY, "emergency_safety")
    if not authenticated:
        return RagRoute(False, STRUCTURED_ONLY, "authentication_required")
    if intent in {GENERAL_INSURANCE_FAQ, MEMBER_BENEFITS}:
        return RagRoute(False, STRUCTURED_ONLY, f"{intent}_fast_path")
    if intent in _TRANSACTIONAL_INTENTS:
        return RagRoute(False, STRUCTURED_ONLY, f"{intent}_fast_path")
    if pending_booking and _matches(normalized, _BOOKING_TERMS):
        return RagRoute(False, STRUCTURED_ONLY, "pending_booking_fast_path")

    matched = _trigger_matches(normalized)
    triggers = [trigger for trigger, _reason in matched]
    signals = _structured_signals(normalized, intent)

    if not matched:
        if "cost" in signals:
            reason = "structured_cost_fast_path"
        elif "coverage" in signals:
            reason = "structured_coverage_fast_path"
        elif intent == "insurance_explanation":
            reason = "structured_explanation_fast_path"
        else:
            reason = "no_plan_knowledge_trigger"
        return RagRoute(
            False,
            STRUCTURED_ONLY,
            reason,
            structured_signals=tuple(signals),
        )

    hint = _query_hint(normalized, triggers)
    if signals and any(signal in {"coverage_check", "cost_estimate", "cost", "coverage"} for signal in signals):
        return RagRoute(
            True,
            MIXED,
            "mixed_structured_and_plan_knowledge",
            query_hint=hint,
            triggers=tuple(triggers),
            structured_signals=tuple(signals),
        )
    return RagRoute(
        True,
        RAG_ONLY,
        matched[0][1],
        query_hint=hint,
        triggers=tuple(triggers),
        structured_signals=tuple(signals),
    )


__all__ = [
    "MIXED",
    "RAG_ONLY",
    "STRUCTURED_ONLY",
    "RagRoute",
    "classify_rag_need",
]
