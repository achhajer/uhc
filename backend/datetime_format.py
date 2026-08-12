"""Human-friendly appointment date/time formatting for user-facing responses."""

from __future__ import annotations

from contextvars import ContextVar, Token
from contextlib import contextmanager
import re
from datetime import datetime, timezone, tzinfo
from typing import Any

try:
    from dateutil.tz import gettz
except ImportError:  # pragma: no cover - dateutil is supplied by the backend stack
    gettz = None


_ISO_DATETIME_PATTERN = re.compile(
    r"(?<!\d)"
    r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}"
    r"(?::\d{2}(?:\.\d+)?)?"
    r"(?:Z|[+-]\d{2}:?\d{2})"
    r"(?!\d)"
)


# Database timestamps are UTC. Keep UTC as the safe API/test default, then let
# each request opt into the browser's IANA timezone for user-facing text. This
# prevents the model/TTS response from disagreeing with the slot cards.
_display_timezone: ContextVar[tzinfo] = ContextVar(
    "display_timezone",
    default=timezone.utc,
)


def _resolve_timezone(name: str | None) -> tzinfo:
    """Resolve a browser timezone without affecting booking logic."""
    normalized = str(name or "").strip()
    if not normalized or normalized.upper() in {"UTC", "ETC/UTC"}:
        return timezone.utc
    if len(normalized) > 128 or gettz is None:
        return timezone.utc
    resolved = gettz(normalized)
    return resolved if resolved is not None else timezone.utc


def set_display_timezone(name: str | None) -> Token:
    """Bind the client timezone for one request/context."""
    return _display_timezone.set(_resolve_timezone(name))


def reset_display_timezone(token: Token) -> None:
    """Restore the previous display timezone after a request/context."""
    _display_timezone.reset(token)


@contextmanager
def display_timezone(name: str | None):
    """Temporarily format user-facing datetimes in a client timezone."""
    token = set_display_timezone(name)
    try:
        yield
    finally:
        reset_display_timezone(token)


def _parse_datetime(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        dt = value
    else:
        if value is None:
            return None

        text = str(value).strip()
        if not text:
            return None
        try:
            dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None

    # Appointment timestamps from Supabase are TIMESTAMPTZ values. Treat a
    # legacy naive value as UTC, then render it in the request's client zone.
    # Booking still uses the original slot_id/timestamp; this affects display
    # and speech only.
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(_display_timezone.get())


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
