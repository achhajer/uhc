"""Centralized privacy helpers for verification input and persistent payloads."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any


REDACTED_VERIFICATION_INPUT = "[REDACTED VERIFICATION INPUT]"

_SENSITIVE_FIELD_NAMES = frozenset(
    {
        "last4_ssn_spoken",
        "birth_year_spoken",
        "ssn",
        "full_ssn",
        "social_security_number",
        "birth_year",
        "date_of_birth",
        "dob",
    }
)
_USER_TEXT_FIELD_NAMES = frozenset(
    {"user_text", "user_prompt", "raw_user_text", "raw_auth_input"}
)
_AUTH_CONTEXT_RE = re.compile(
    r"\b(?:ssn|social\s+security|last\s+(?:4|four)|birth\s+year|"
    r"year\s+(?:were|was)\s+(?:you|i)\s+born|verification|"
    r"verify(?:ing)?\s+(?:my|your|identity))\b",
    re.IGNORECASE,
)
_SSN_LIKE_RE = re.compile(r"\b(?:\d{3}[- ]\d{2}[- ]\d{4}|\d{9})\b")
_SENSITIVE_ASSIGNMENT_RE = re.compile(
    r"\b(?:last4_ssn_spoken|birth_year_spoken|full_ssn|social_security_number|"
    r"birth_year|date_of_birth|dob)\b['\"]?\s*[:=]\s*(?:'[^']*'|\"[^\"]*\"|[^,}\s]+)",
    re.IGNORECASE,
)
_FOUR_DIGIT_RE = re.compile(r"^\d{4}$")
_DIGIT_WORDS = frozenset(
    {
        "zero",
        "oh",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
    }
)


def _compact(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", (text or "").lower()).strip()


def _looks_like_four_spoken_digits(text: str) -> bool:
    words = re.findall(r"[a-z]+", (text or "").lower())
    return len(words) == 4 and all(word in _DIGIT_WORDS for word in words)


def _looks_like_birth_year(text: str) -> bool:
    compact = _compact(text)
    return bool(
        _FOUR_DIGIT_RE.fullmatch(compact)
        or re.search(r"\b(?:19|20)\d{2}\b", (text or ""))
        or re.search(r"\b(?:nineteen|twenty)\b", (text or "").lower())
    )


def is_sensitive_auth_turn(text: str, auth_stage: str | None = None) -> bool:
    """Identify verification input without redacting ordinary four-digit costs."""
    if not isinstance(text, str) or not text.strip():
        return False

    if _AUTH_CONTEXT_RE.search(text) or _SSN_LIKE_RE.search(text):
        return True

    compact = _compact(text)
    # A standalone four-digit turn is how the current prototype receives both
    # last-four SSN digits and birth year. A number embedded in normal prose,
    # such as "$1200", is intentionally not treated as auth input.
    if _FOUR_DIGIT_RE.fullmatch(compact):
        return True

    if auth_stage in {"awaiting_ssn", "ssn", "verification"}:
        return _looks_like_four_spoken_digits(text)
    if auth_stage in {"awaiting_birth_year", "birth_year"}:
        return _looks_like_birth_year(text)
    return False


def redact_sensitive_user_text(
    text: str,
    auth_stage: str | None = None,
) -> str:
    """Replace a sensitive verification utterance with a fixed safe marker."""
    if is_sensitive_auth_turn(text, auth_stage=auth_stage):
        return REDACTED_VERIFICATION_INPUT
    return text


def redact_auth_input(text: str, auth_stage: str | None = None) -> str:
    """Compatibility alias for callers that explicitly sanitize auth input."""
    return redact_sensitive_user_text(text, auth_stage=auth_stage)


def _redact_embedded_sensitive_text(text: str) -> str:
    """Redact SSN-shaped values inside non-user strings without broad digit masking."""
    redacted = _SSN_LIKE_RE.sub(REDACTED_VERIFICATION_INPUT, text)
    redacted = _SENSITIVE_ASSIGNMENT_RE.sub(
        lambda match: f"{match.group(0).split(':', 1)[0].split('=', 1)[0].rstrip()}={REDACTED_VERIFICATION_INPUT}",
        redacted,
    )
    return redacted


def sanitize_log_payload(payload: Any, auth_stage: str | None = None) -> Any:
    """Recursively sanitize a payload before it is written to a log or transcript."""
    if isinstance(payload, Mapping):
        role = str(payload.get("role", "")).lower()
        sanitized: dict[Any, Any] = {}
        for key, value in payload.items():
            key_text = str(key)
            key_lower = key_text.lower()

            if key_lower in _SENSITIVE_FIELD_NAMES:
                sanitized[key] = REDACTED_VERIFICATION_INPUT if value is not None else value
            elif key_lower in _USER_TEXT_FIELD_NAMES:
                sanitized[key] = redact_sensitive_user_text(
                    str(value), auth_stage=auth_stage
                ) if value is not None else value
            elif key_lower in {"text", "content", "message"} and role == "user":
                sanitized[key] = redact_sensitive_user_text(
                    str(value), auth_stage=auth_stage
                ) if value is not None else value
            elif isinstance(value, str):
                sanitized[key] = _redact_embedded_sensitive_text(value)
            else:
                sanitized[key] = sanitize_log_payload(value, auth_stage=auth_stage)
        return sanitized

    if isinstance(payload, list):
        return [sanitize_log_payload(item, auth_stage=auth_stage) for item in payload]
    if isinstance(payload, tuple):
        return tuple(sanitize_log_payload(item, auth_stage=auth_stage) for item in payload)
    if isinstance(payload, str):
        return _redact_embedded_sensitive_text(payload)
    return payload
