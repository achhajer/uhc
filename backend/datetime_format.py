"""Human-friendly appointment date/time formatting for user-facing responses."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any


_ISO_DATETIME_PATTERN = re.compile(
    r"(?<!\d)"
    r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}"
    r"(?::\d{2}(?:\.\d+)?)?"
    r"(?:Z|[+-]\d{2}:?\d{2})"
    r"(?!\d)"
)


def _parse_datetime(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return value
    if value is None:
        return None

    text = str(value).strip()
    if not text:
        return None
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None


def format_time_for_user(value: Any) -> str | None:
    """Return a speech-friendly time, omitting zero minutes and seconds."""
    dt = _parse_datetime(value)
    if dt is None:
        return str(value).strip() if value is not None and str(value).strip() else None

    hour = dt.hour % 12 or 12
    minutes = f":{dt.minute:02d}" if dt.minute else ""
    meridiem = "AM" if dt.hour < 12 else "PM"
    return f"{hour}{minutes} {meridiem}"


def format_datetime_for_user(value: Any) -> str | None:
    """Return an appointment timestamp without ISO punctuation or seconds."""
    dt = _parse_datetime(value)
    if dt is None:
        return str(value).strip() if value is not None and str(value).strip() else None

    return f"{dt.strftime('%a %b')} {dt.day} at {format_time_for_user(dt)}"


def normalize_datetime_text(text: str) -> str:
    """Replace ISO timestamps that may have leaked into an LLM reply."""
    if not text:
        return text

    return _ISO_DATETIME_PATTERN.sub(
        lambda match: format_datetime_for_user(match.group(0)) or match.group(0),
        text,
    )
