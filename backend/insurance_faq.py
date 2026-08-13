"""Controlled, voice-sized health-insurance terminology support.

The FAQ layer is intentionally local and deterministic.  It handles common
definitions without a model, plan-document retrieval, or member lookup.  A
separate classification result lets the application escalate questions about
the member's actual benefits to the existing member-profile tool.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any


GENERAL_INSURANCE_FAQ = "general_insurance_faq"
MEMBER_BENEFITS = "member_benefits"


@dataclass(frozen=True)
class InsuranceFaqEntry:
    """One short, plan-agnostic explanation suitable for voice output."""

    concept: str
    answer: str
    aliases: tuple[str, ...]


@dataclass(frozen=True)
class InsuranceQuestion:
    """The deterministic result used by intent and response routing."""

    intent: str
    concepts: tuple[str, ...]
    normalized_text: str
    comparison: tuple[str, ...] = ()
    hybrid: bool = False
    definition_requested: bool = False

    @property
    def concept(self) -> str | None:
        return self.concepts[0] if self.concepts else None


# This is deliberately a small structured knowledge source rather than a
# prompt-sized block.  Keep each answer to one or two spoken sentences.
FAQ_KNOWLEDGE_BASE: dict[str, InsuranceFaqEntry] = {
    "copay": InsuranceFaqEntry(
        "copay",
        "A copay is a fixed amount you pay for certain covered healthcare services, such as a doctor's visit. The exact amount depends on your plan.",
        ("copay", "co pay"),
    ),
    "deductible": InsuranceFaqEntry(
        "deductible",
        "A deductible is the amount you generally pay for covered healthcare services before your insurance begins sharing more of the cost. Your actual deductible depends on your plan.",
        ("deductible", "deductables"),
    ),
    "coinsurance": InsuranceFaqEntry(
        "coinsurance",
        "Coinsurance is the percentage of a covered cost you pay after applicable deductible requirements are met. With 20% coinsurance, you may pay 20% of the allowed amount and the plan pays the rest.",
        ("coinsurance", "coin insurance"),
    ),
    "premium": InsuranceFaqEntry(
        "premium",
        "A premium is the regular amount you pay to keep your health insurance active, usually monthly. It is separate from what you may pay when you receive care.",
        ("premium", "premiums"),
    ),
    "out_of_pocket_maximum": InsuranceFaqEntry(
        "out_of_pocket_maximum",
        "An out-of-pocket maximum is the most you pay during a plan period for covered in-network services before the plan generally pays 100% of the allowed amount. Premiums and some non-covered or out-of-network costs may not count.",
        (
            "out of pocket maximum",
            "out of pocket max",
            "out of pocket limit",
            "out of pocket",
            "oop maximum",
            "oop max",
            "oop",
        ),
    ),
    "in_network": InsuranceFaqEntry(
        "in_network",
        "In-network providers have contracts with your health plan and usually cost less because they accept the plan's negotiated rates.",
        ("in network",),
    ),
    "out_of_network": InsuranceFaqEntry(
        "out_of_network",
        "Out-of-network providers do not have a contract with your plan. They may cost more or may not be covered, depending on your plan.",
        ("out of network",),
    ),
    "provider_network": InsuranceFaqEntry(
        "provider_network",
        "A provider network is the group of doctors, hospitals, and other healthcare professionals that have agreements with an insurance plan.",
        ("provider network", "network of providers"),
    ),
    "covered_service": InsuranceFaqEntry(
        "covered_service",
        "A covered service is healthcare your plan includes under its benefits. Coverage can still depend on network, medical necessity, limits, and authorization rules.",
        ("covered service", "covered services"),
    ),
    "excluded_service": InsuranceFaqEntry(
        "excluded_service",
        "An excluded service is something your plan does not cover. You generally pay the full cost unless another benefit or exception applies.",
        ("excluded service", "excluded services", "service exclusion"),
    ),
    "prior_authorization": InsuranceFaqEntry(
        "prior_authorization",
        "Prior authorization is approval your plan may require before certain services, medicines, or procedures. It is not a guarantee that the service will be paid for.",
        (
            "prior authorization",
            "preauthorization",
            "pre authorization",
            "prior auth",
            "pre auth",
        ),
    ),
    "referral": InsuranceFaqEntry(
        "referral",
        "A referral is a recommendation or authorization from one healthcare professional, often your primary care doctor, to see another provider. Whether your plan requires one depends on the plan.",
        ("referral", "referrals"),
    ),
    "claim": InsuranceFaqEntry(
        "claim",
        "A claim is a request sent to an insurance plan asking it to process and pay for covered care.",
        ("claim", "claims"),
    ),
    "eob": InsuranceFaqEntry(
        "eob",
        "An Explanation of Benefits, or EOB, is a statement from your plan showing how a claim was processed, what the plan allowed, and what you may owe. It is not a bill.",
        ("eob", "explanation of benefits"),
    ),
    "medical_necessity": InsuranceFaqEntry(
        "medical_necessity",
        "Medical necessity means a service is appropriate and needed to diagnose or treat a health condition under plan and clinical rules. The plan may review this before paying.",
        ("medical necessity", "medically necessary"),
    ),
    "preventive_care": InsuranceFaqEntry(
        "preventive_care",
        "Preventive care helps prevent illness or find it early, such as screenings and vaccines. Many plans cover qualifying in-network preventive care at low or no cost, but details vary.",
        ("preventive care", "preventative care"),
    ),
    "primary_care_physician": InsuranceFaqEntry(
        "primary_care_physician",
        "A primary care physician, or PCP, is the doctor who provides routine care and helps coordinate your healthcare.",
        ("primary care physician", "primary care doctor", "pcp"),
    ),
    "specialist": InsuranceFaqEntry(
        "specialist",
        "A specialist is a healthcare professional who focuses on a particular area, such as cardiology or dermatology.",
        ("specialist", "specialists"),
    ),
    "hmo": InsuranceFaqEntry(
        "hmo",
        "An HMO usually uses a network and may require a primary care doctor and referrals for specialist care. Out-of-network care is often limited except for emergencies.",
        ("hmo", "health maintenance organization"),
    ),
    "ppo": InsuranceFaqEntry(
        "ppo",
        "A PPO usually lets you see in-network or out-of-network providers without a referral, but out-of-network care generally costs more.",
        ("ppo", "preferred provider organization"),
    ),
    "pos_plan": InsuranceFaqEntry(
        "pos_plan",
        "A POS plan combines features of HMOs and PPOs. It may use a primary care doctor and referrals while offering some out-of-network coverage.",
        ("pos", "pos plan", "point of service plan", "point of service"),
    ),
    "epo": InsuranceFaqEntry(
        "epo",
        "An EPO generally covers care only from in-network providers, except emergencies, and usually does not require specialist referrals.",
        ("epo", "exclusive provider organization"),
    ),
    "formulary": InsuranceFaqEntry(
        "formulary",
        "A formulary is a plan's list of prescription medicines it covers. Medicines may have different costs or rules on that list.",
        ("formulary", "drug formulary"),
    ),
    "prescription_drug_tier": InsuranceFaqEntry(
        "prescription_drug_tier",
        "A prescription drug tier is a pricing level on a formulary. Lower tiers often cost less, while higher tiers may cost more.",
        ("prescription drug tier", "drug tier", "medication tier", "prescription tier"),
    ),
    "allowed_amount": InsuranceFaqEntry(
        "allowed_amount",
        "The allowed amount, or negotiated rate, is the maximum amount a plan recognizes for a covered service. Cost sharing is often based on this amount, not the provider's full charge.",
        ("allowed amount", "negotiated rate", "allowed charge"),
    ),
    "balance_billing": InsuranceFaqEntry(
        "balance_billing",
        "Balance billing is when an out-of-network provider bills you for the difference between their charge and the plan's allowed amount. It may be restricted or prohibited in some situations.",
        ("balance billing", "balanced billing"),
    ),
    "member_responsibility": InsuranceFaqEntry(
        "member_responsibility",
        "Member responsibility is the amount you may owe for covered care after the plan processes it, such as a deductible, copay, coinsurance, or non-covered amount.",
        ("member responsibility", "patient responsibility", "your responsibility"),
    ),
    "dependent": InsuranceFaqEntry(
        "dependent",
        "A dependent is a person covered under someone else's health plan, such as a child or spouse.",
        ("dependent", "dependents"),
    ),
    "policyholder": InsuranceFaqEntry(
        "policyholder",
        "The policyholder, or subscriber, is the person who holds the insurance policy or enrolls in the plan.",
        ("policyholder", "policy holder", "subscriber"),
    ),
    "benefit": InsuranceFaqEntry(
        "benefit",
        "A benefit is a healthcare service, item, or cost-sharing feature included in a health plan.",
        ("benefit", "benefits"),
    ),
    "eligibility": InsuranceFaqEntry(
        "eligibility",
        "Eligibility means whether you qualify for coverage under a health plan at a given time. Eligibility alone does not guarantee that a specific service is covered.",
        ("eligibility", "eligible"),
    ),
    "effective_date": InsuranceFaqEntry(
        "effective_date",
        "The effective date is the date your coverage begins.",
        ("effective date", "coverage start date", "start date"),
    ),
    "termination_date": InsuranceFaqEntry(
        "termination_date",
        "The termination date is the date your coverage ends, if one applies.",
        ("termination date", "coverage end date", "end date"),
    ),
}


_DIRECT_MEMBER_CONCEPTS = frozenset(
    {
        "copay",
        "deductible",
        "coinsurance",
        "premium",
        "out_of_pocket_maximum",
        "eligibility",
        "effective_date",
        "termination_date",
        "benefit",
        "member_responsibility",
    }
)

_COMPARISON_RESPONSES: dict[frozenset[str], str] = {
    frozenset({"copay", "coinsurance"}): (
        "A copay is a fixed dollar amount, while coinsurance is a percentage of the allowed cost. Your plan can use either or both, and the exact amounts depend on your benefits."
    ),
    frozenset({"deductible", "out_of_pocket_maximum"}): (
        "A deductible is what you generally pay before insurance shares more of the cost. An out-of-pocket maximum is the most you pay for covered in-network care during the plan period; after reaching it, the plan generally pays the full allowed amount."
    ),
    frozenset({"hmo", "ppo"}): (
        "An HMO usually keeps care within a network and may require a primary care doctor and referrals. A PPO usually offers more provider choice, including out-of-network care at a higher cost; exact rules depend on the plan."
    ),
}


def normalize_insurance_text(text: str) -> str:
    """Normalize common voice transcription variants without broad fuzzy matching."""
    normalized = (text or "").lower().replace("\u2019", "'")
    normalized = normalized.replace("&", " and ")
    normalized = re.sub(r"[^a-z0-9$% ]", " ", normalized)
    normalized = re.sub(r"\bco[\s-]*pay\b", "copay", normalized)
    normalized = re.sub(r"\bcoin[\s-]*insurance\b", "coinsurance", normalized)
    normalized = re.sub(r"\bdeductable\b", "deductible", normalized)
    normalized = re.sub(r"\be[\s-]*o[\s-]*b\b", "eob", normalized)
    normalized = re.sub(
        r"\b(?:prior|pre)[\s-]*(?:auth|authorization)\b",
        "prior authorization",
        normalized,
    )
    normalized = re.sub(r"\bp[\s-]*c[\s-]*p\b", "pcp", normalized)
    return re.sub(r"\s+", " ", normalized).strip()


def _matched_concepts(normalized: str) -> tuple[str, ...]:
    matches: list[tuple[int, str]] = []
    for concept, entry in FAQ_KNOWLEDGE_BASE.items():
        for alias in entry.aliases:
            normalized_alias = normalize_insurance_text(alias)
            match = re.search(
                rf"(?<![a-z0-9]){re.escape(normalized_alias)}(?![a-z0-9])",
                normalized,
            )
            if match:
                matches.append((match.start(), concept))
                break
    matches.sort(key=lambda item: item[0])
    return tuple(dict.fromkeys(concept for _position, concept in matches))


def _definition_requested(normalized: str) -> bool:
    return bool(
        re.search(
            r"\b(?:what is|what are|what does|what do|define|meaning of|explain|tell me about)\b",
            normalized,
        )
        or "difference between" in normalized
        or re.search(r"\bcompare\b|\bversus\b|\bvs\b", normalized)
        or "like i m new" in normalized
    )


def _personal_markers(normalized: str) -> bool:
    return bool(
        re.search(
            r"\b(?:my|mine|our|ours|for me|what do i|what is mine|what s mine|how much do i|how much is mine|how many do i)\b",
            normalized,
        )
        or re.search(r"\b(?:am i|can i|do i|have i|is my|does my)\b", normalized)
        or re.search(r"\bhow much\b.*\b(?:do i|have)\b", normalized)
        or re.search(r"\b(?:remaining|left)\b", normalized)
    )


def _plan_document_or_transactional_request(normalized: str) -> bool:
    """Keep plan-specific rules and provider requests on their existing routes."""
    return bool(
        re.search(
            r"\b(?:does my plan|what does my plan say|under my plan|my plan require|requires?|requirement|covered|coverage|find|search|book|schedule|appointment)\b",
            normalized,
        )
        or re.search(r"\b(?:this|that) (?:doctor|provider|service|visit)\b", normalized)
    )


def _generic_plan_type_question(normalized: str) -> bool:
    return bool(
        re.search(
            r"\b(?:does|do) (?:a|an|the)? ?(?:hmo|ppo|pos|epo)\b.*\b(?:have|allow|cover)\b",
            normalized,
        )
        or re.search(r"\b(?:ppo|hmo|pos|epo)\b.*\bout of network\b", normalized)
    )


def _is_short_standalone_question(normalized: str, concepts: tuple[str, ...]) -> bool:
    if not concepts or len(normalized.split()) > 6:
        return False
    return not re.search(
        r"\b(?:my|mine|our|find|search|book|schedule|appointment|doctor|provider|plan|cost|price|estimate|pay|paying)\b",
        normalized,
    )


def classify_insurance_question(
    text: str,
    *,
    last_concept: str | None = None,
) -> InsuranceQuestion | None:
    """Classify a terminology question without making a network call.

    A generic definition is eligible for the local FAQ path.  A personal
    value request is eligible for the existing member-profile path only for
    concepts that can be safely answered from that profile.  Other personal
    plan questions return ``None`` so the established coverage/RAG/provider
    router can handle them.
    """
    normalized = normalize_insurance_text(text)
    concepts = _matched_concepts(normalized)
    definition_requested = _definition_requested(normalized)
    personal = _personal_markers(normalized)
    comparison = (
        tuple(concepts)
        if len(concepts) >= 2
        and (
            "difference between" in normalized
            or re.search(r"\bcompare\b|\bversus\b|\bvs\b", normalized)
        )
        else ()
    )

    if not concepts and last_concept in _DIRECT_MEMBER_CONCEPTS and (
        re.search(r"\b(?:mine|my|left|remaining)\b", normalized)
        or "how much" in normalized
    ):
        concepts = (last_concept,)
        personal = True

    if not concepts:
        return None

    if personal:
        if _plan_document_or_transactional_request(normalized):
            return None
        if not set(concepts) & _DIRECT_MEMBER_CONCEPTS:
            if definition_requested:
                return InsuranceQuestion(
                    intent=GENERAL_INSURANCE_FAQ,
                    concepts=concepts,
                    normalized_text=normalized,
                    comparison=comparison,
                    definition_requested=definition_requested,
                )
            return None
        return InsuranceQuestion(
            intent=MEMBER_BENEFITS,
            concepts=concepts,
            normalized_text=normalized,
            comparison=comparison,
            hybrid=definition_requested or bool(comparison),
            definition_requested=definition_requested,
        )

    if not (
        definition_requested
        or comparison
        or _generic_plan_type_question(normalized)
        or _is_short_standalone_question(normalized, concepts)
    ):
        return None

    return InsuranceQuestion(
        intent=GENERAL_INSURANCE_FAQ,
        concepts=concepts,
        normalized_text=normalized,
        comparison=comparison,
        definition_requested=definition_requested,
    )


def answer_general_insurance_question(question: InsuranceQuestion) -> str:
    """Return the controlled short answer for a generic FAQ question."""
    if question.comparison:
        comparison_answer = _COMPARISON_RESPONSES.get(frozenset(question.comparison))
        if comparison_answer:
            return comparison_answer

    concepts = set(question.concepts)
    if {"ppo", "out_of_network"}.issubset(concepts) or (
        "ppo" in concepts and "out of network" in question.normalized_text
    ):
        return (
            "Many PPOs include out-of-network coverage, but it usually costs more and may have a separate deductible or out-of-pocket rules. Your plan documents determine the exact benefit."
        )

    entry = FAQ_KNOWLEDGE_BASE.get(question.concept or "")
    if entry is not None:
        return entry.answer
    return "I can explain common health-insurance terms, but I need the term you want to know about."


def _format_currency(value: Any) -> str | None:
    try:
        amount = float(value)
    except (TypeError, ValueError):
        return None
    if amount.is_integer():
        return f"${amount:,.0f}"
    return f"${amount:,.2f}"


def _format_percent(value: Any) -> str | None:
    try:
        amount = float(value)
    except (TypeError, ValueError):
        return None
    return f"{amount:g}%"


def _format_date(value: Any) -> str | None:
    if value in (None, ""):
        return None
    try:
        parsed = datetime.fromisoformat(str(value))
        return parsed.strftime("%B %d, %Y").replace(" 0", " ")
    except (TypeError, ValueError):
        return str(value)


def answer_member_insurance_question(
    question: InsuranceQuestion,
    profile: dict[str, Any],
) -> str:
    """Combine a safe definition with values returned by ``get_member_profile``."""
    concept = next(
        (item for item in question.concepts if item in _DIRECT_MEMBER_CONCEPTS),
        question.concept,
    )
    normalized = question.normalized_text
    definition = answer_general_insurance_question(question)

    if concept == "deductible":
        total = _format_currency(profile.get("deductible_total"))
        remaining = _format_currency(profile.get("deductible_remaining"))
        if total and remaining:
            detail = f"Your deductible is {total} total, and {remaining} remains."
            if question.hybrid or question.definition_requested:
                return f"{definition} {detail}"
            return f"You have {remaining} remaining on your {total} deductible."
        return f"{definition} I could not find the current deductible amount in your benefits data."

    if concept == "out_of_pocket_maximum":
        maximum = _format_currency(profile.get("oop_max"))
        remaining = _format_currency(profile.get("oop_remaining"))
        if maximum and remaining:
            if question.hybrid or question.definition_requested:
                return f"{definition} Your out-of-pocket maximum is {maximum}, with {remaining} remaining."
            if "how much" in normalized or "remaining" in normalized or "left" in normalized:
                return f"You have {remaining} remaining toward your {maximum} out-of-pocket maximum."
            return f"{definition} Your out-of-pocket maximum is {maximum}, with {remaining} remaining."
        return f"{definition} I could not find the current out-of-pocket amount in your benefits data."

    if concept == "copay":
        specialist = _format_currency(profile.get("specialist_copay"))
        primary_care = _format_currency(profile.get("pcp_copay"))
        if re.search(r"\b(?:specialist|specialty)\b", normalized) and specialist:
            return f"{definition} Your specialist copay is {specialist}."
        if re.search(r"\b(?:pcp|primary care|primary doctor)\b", normalized) and primary_care:
            return f"{definition} Your primary-care copay is {primary_care}."
        if specialist and primary_care:
            return f"{definition} Your plan lists a {primary_care} primary-care copay and a {specialist} specialist copay."
        if specialist or primary_care:
            return f"{definition} Your member benefits list a {specialist or primary_care} copay."
        return f"{definition} I could not find the current copay amount in your benefits data."

    if concept == "coinsurance":
        percentage = _format_percent(profile.get("default_coinsurance_pct"))
        if percentage:
            return f"{definition} Your plan lists {percentage} coinsurance."
        return f"{definition} I could not find the current coinsurance rate in your benefits data."

    if concept == "eligibility":
        status = profile.get("is_active")
        if isinstance(status, bool):
            return f"{definition} Your membership is currently {'active' if status else 'not active'} in the member benefits system."
        return f"{definition} I could not confirm your current eligibility status."

    if concept == "effective_date":
        date = _format_date(profile.get("effective_date"))
        return f"{definition} Your coverage effective date is {date or 'not listed in the member benefits data'}."

    if concept == "termination_date":
        date = _format_date(profile.get("termination_date"))
        if date:
            return f"{definition} Your coverage termination date is {date}."
        return f"{definition} Your member benefits do not list a termination date."

    if concept == "premium":
        return f"{definition} I do not have a member-specific premium amount in the benefits data I can access."

    return f"{definition} I do not have a member-specific value for that term in the benefits data I can access."


__all__ = [
    "FAQ_KNOWLEDGE_BASE",
    "GENERAL_INSURANCE_FAQ",
    "InsuranceFaqEntry",
    "InsuranceQuestion",
    "MEMBER_BENEFITS",
    "answer_general_insurance_question",
    "answer_member_insurance_question",
    "classify_insurance_question",
    "normalize_insurance_text",
]
