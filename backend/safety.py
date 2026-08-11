"""Deterministic safety checks used before normal agent processing."""

from __future__ import annotations

import re


# Keep one emergency vocabulary for both the HTTP guard and specialist routing.
EMERGENCY_PHRASES: tuple[str, ...] = (
    "chest pain",
    "chest tightness",
    "difficulty breathing",
    "can't breathe",
    "cannot breathe",
    "shortness of breath",
    "stroke",
    "face drooping",
    "face is drooping",
    "arm weakness",
    "arm is weak",
    "speech difficulty",
    "slurred speech",
    "speech is slurred",
    "severe bleeding",
    "uncontrolled bleeding",
    "unconscious",
    "not breathing",
    "heart attack",
    "crushing pressure",
)


def _normalize(text: str) -> str:
    """Normalize punctuation and whitespace for phrase matching."""
    normalized = (text or "").lower()
    normalized = normalized.replace("\u2019", "'").replace("\u2018", "'")
    return re.sub(r"\s+", " ", normalized).strip()


def detect_emergency(text: str) -> dict[str, str | bool | None]:
    """Return a deterministic emergency match without invoking the LLM or DB."""
    normalized = _normalize(text)
    for phrase in EMERGENCY_PHRASES:
        if phrase in normalized:
            return {
                "is_emergency": True,
                "matched_phrase": phrase,
                "severity": "emergency",
            }

    return {
        "is_emergency": False,
        "matched_phrase": None,
        "severity": None,
    }


EMERGENCY_REPLY = (
    "This could be a medical emergency. Please call 911 now or go to the nearest "
    "emergency department."
)
