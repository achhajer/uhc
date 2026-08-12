"""Deterministic natural-language procedure resolution.

Members describe services in ordinary language, while the benefits tables use
CPT codes.  This module owns the small, auditable vocabulary used to bridge
those representations.  The database migration/seed provides the production
alias table; the local catalogue keeps the prototype useful while a deployment
is being migrated and makes the safety behavior testable without an LLM.
"""

from __future__ import annotations

import re
from typing import Any


PROCEDURE_ALIASES: dict[str, tuple[str, ...]] = {
    "CPT-73721": (
        "knee MRI",
        "MRI knee",
        "MRI of knee",
        "knee scan",
        "knee magnetic resonance",
        "knee imaging",
    ),
    "CPT-72148": (
        "back MRI",
        "lower back MRI",
        "lumbar MRI",
        "spine MRI",
        "lumbar spine scan",
    ),
    "CPT-93000": (
        "ECG",
        "EKG",
        "electrocardiogram",
        "heart tracing",
    ),
    "CPT-93306": (
        "echocardiogram",
        "echo",
        "heart ultrasound",
        "cardiac ultrasound",
    ),
    "CPT-27447": (
        "knee replacement",
        "total knee replacement",
        "knee surgery replacement",
    ),
    "CPT-27130": (
        "hip replacement",
        "total hip replacement",
    ),
    "CPT-11100": (
        "skin biopsy",
        "biopsy of skin",
        "mole biopsy",
    ),
    "CPT-99213": (
        "doctor visit",
        "office visit",
        "specialist visit",
        "consultation",
        "follow-up visit",
    ),
}


PROCEDURE_DETAILS: dict[str, dict[str, Any]] = {
    "CPT-73721": {
        "description": "MRI knee without contrast",
        "category": "Imaging",
        "typical_cost": 1100.0,
    },
    "CPT-72148": {
        "description": "MRI lumbar spine without contrast",
        "category": "Imaging",
        "typical_cost": 1100.0,
    },
    "CPT-93000": {
        "description": "Electrocardiogram (ECG) with interpretation",
        "category": "Diagnostic",
        "typical_cost": 200.0,
    },
    "CPT-93306": {
        "description": "Complete transthoracic echocardiogram",
        "category": "Imaging",
        "typical_cost": 1800.0,
    },
    "CPT-27447": {
        "description": "Total knee arthroplasty",
        "category": "Surgery",
        "typical_cost": 28000.0,
    },
    "CPT-27130": {
        "description": "Total hip arthroplasty",
        "category": "Surgery",
        "typical_cost": 24000.0,
    },
    "CPT-11100": {
        "description": "Skin biopsy, single lesion",
        "category": "Procedure",
        "typical_cost": 350.0,
    },
    "CPT-99213": {
        "description": "Established-patient office visit",
        "category": "Office Visit",
        "typical_cost": 200.0,
    },
    "CPT-99214": {
        "description": "Established-patient office visit, high complexity",
        "category": "Office Visit",
        "typical_cost": 300.0,
    },
    "CPT-96127": {
        "description": "Behavioral health screening",
        "category": "Screening",
        "typical_cost": 80.0,
    },
}


def normalize_procedure_text(text: str) -> str:
    """Normalize punctuation and whitespace for deterministic matching."""
    normalized = (text or "").lower().replace("&", " and ")
    normalized = re.sub(r"[^a-z0-9-]+", " ", normalized)
    return re.sub(r"\s+", " ", normalized).strip()


def clarification_query_for_procedure(user_text: str) -> str:
    """Turn a body-part clarification answer into a known MRI alias.

    This helper is intentionally only used after the application has already
    asked which body part an MRI is for.  A body-part phrase by itself is not
    treated as a procedure request elsewhere in the resolver.
    """
    normalized = normalize_procedure_text(user_text)
    mentions_knee = re.search(r"\b(?:knee|knees)\b", normalized) is not None
    mentions_spine = re.search(
        r"\b(?:back|lower back|spine|spinal|lumbar)\b", normalized
    ) is not None

    # Do not silently choose when the clarification names multiple body-part
    # families.  The caller will ask a focused follow-up instead.
    if mentions_knee and not mentions_spine:
        return "knee MRI"
    if mentions_spine and not mentions_knee:
        return "back MRI"
    return user_text


def _phrase_in_text(phrase: str, normalized_text: str) -> bool:
    phrase_norm = normalize_procedure_text(phrase)
    if not phrase_norm:
        return False
    return re.search(rf"(?<![a-z0-9]){re.escape(phrase_norm)}(?![a-z0-9])", normalized_text) is not None


def _detail(code: str) -> dict[str, Any]:
    return {
        "procedure_code": code,
        **PROCEDURE_DETAILS.get(
            code,
            {
                "description": code,
                "category": "Unknown",
                "typical_cost": None,
            },
        ),
    }


def describe_procedure_code(procedure_code: str) -> dict[str, Any] | None:
    """Return safe local metadata for a known CPT code."""
    code = (procedure_code or "").strip().upper()
    if code not in PROCEDURE_DETAILS:
        return None
    return _detail(code)


def _ambiguous(options: list[str], reason: str) -> dict[str, Any]:
    return {
        "matched": False,
        "ambiguous": True,
        "reason": reason,
        "options": [_detail(code) for code in options],
    }


def resolve_procedure_alias(
    user_text: str,
    alias_rows: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Resolve a member phrase to one CPT code or an explicit clarification.

    A generic MRI request is intentionally ambiguous.  The resolver never
    silently picks a body part when more than one procedure is plausible.
    """
    normalized = normalize_procedure_text(user_text)

    explicit_codes = re.findall(r"\bcpt[- ]?(\d{5})\b", normalized)
    for digits in explicit_codes:
        code = f"CPT-{digits}"
        if code in PROCEDURE_DETAILS:
            return {
                "matched": True,
                "ambiguous": False,
                "procedure_code": code,
                "description": PROCEDURE_DETAILS[code]["description"],
                "matched_alias": code,
                "typical_cost": PROCEDURE_DETAILS[code]["typical_cost"],
            }

    candidates: list[tuple[int, str, str]] = []
    catalog = alias_rows if alias_rows is not None else alias_seed_rows()
    for row in catalog:
        code = str(row.get("procedure_code") or "").upper()
        alias = str(row.get("alias_text") or "")
        if code and alias and _phrase_in_text(alias, normalized):
            candidates.append((len(normalize_procedure_text(alias)), code, alias))

    if candidates:
        codes = sorted({code for _, code, _ in candidates})
        if len(codes) > 1:
            return _ambiguous(codes, "multiple procedure aliases matched")
        _, code, alias = max(candidates, key=lambda item: item[0])
        return {
            "matched": True,
            "ambiguous": False,
            "procedure_code": code,
            "description": PROCEDURE_DETAILS[code]["description"],
            "matched_alias": alias,
            "typical_cost": PROCEDURE_DETAILS[code]["typical_cost"],
        }

    # Generic imaging language is useful, but must ask for the body part.
    if re.search(r"\b(?:mri|magnetic resonance|scan)\b", normalized):
        return _ambiguous(["CPT-73721", "CPT-72148"], "generic MRI or scan")

    return {
        "matched": False,
        "ambiguous": False,
        "procedure_code": None,
        "description": None,
        "matched_alias": None,
        "options": [],
    }


def alias_seed_rows() -> list[dict[str, str]]:
    """Return rows for the migration/seed script."""
    return [
        {"alias_text": alias, "procedure_code": code}
        for code, aliases in PROCEDURE_ALIASES.items()
        for alias in aliases
    ]
