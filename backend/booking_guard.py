"""Application-level booking confirmation gate.

The LLM may suggest or attempt a booking, but only this module can authorize
the existing database booking function for a session with an explicit
confirmation.
"""

from __future__ import annotations

import contextvars
import re
import threading
from dataclasses import dataclass
from typing import Any, Callable


class BookingStateError(ValueError):
    """The requested booking does not match the session's pending state."""


class BookingConfirmationRequired(BookingStateError):
    """A pending appointment exists but explicit confirmation is missing."""


@dataclass(frozen=True)
class PendingBooking:
    session_id: str
    member_id: int
    provider_id: int
    slot_id: int
    procedure_code: str | None
    provider_name: str | None = None
    slot_datetime: str | None = None
    pending_booking: bool = True
    pending_booking_confirmed: bool = False

    def as_dict(self, include_internal: bool = False) -> dict[str, Any]:
        """Return public booking details without session/member internals."""
        payload = {
            "provider_id": self.provider_id,
            "slot_id": self.slot_id,
            "procedure_code": self.procedure_code,
            "provider_name": self.provider_name,
            "slot_datetime": self.slot_datetime,
            "pending_booking": self.pending_booking,
            "pending_booking_confirmed": self.pending_booking_confirmed,
        }
        if include_internal:
            payload.update({"session_id": self.session_id, "member_id": self.member_id})
        return payload


_pending_bookings: dict[str, PendingBooking] = {}
_pending_lock = threading.RLock()
_authorized_session: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "authorized_booking_session", default=None
)


def _same_booking(
    pending: PendingBooking,
    member_id: int,
    provider_id: int,
    slot_id: int,
    procedure_code: str | None,
) -> bool:
    return (
        pending.member_id == int(member_id)
        and pending.provider_id == int(provider_id)
        and pending.slot_id == int(slot_id)
        and pending.procedure_code == procedure_code
    )


def get_pending_booking(session_id: str | None) -> PendingBooking | None:
    if not session_id:
        return None
    with _pending_lock:
        return _pending_bookings.get(session_id)


def register_pending_booking(
    session_id: str | None,
    member_id: int,
    provider_id: int,
    slot_id: int,
    procedure_code: str | None,
    provider_name: str | None = None,
    slot_datetime: str | None = None,
) -> PendingBooking | None:
    """Record the candidate appointment without touching the database."""
    if not session_id:
        return None

    candidate = PendingBooking(
        session_id=session_id,
        member_id=int(member_id),
        provider_id=int(provider_id),
        slot_id=int(slot_id),
        procedure_code=procedure_code,
        provider_name=provider_name,
        slot_datetime=slot_datetime,
    )
    with _pending_lock:
        existing = _pending_bookings.get(session_id)
        if existing and existing.pending_booking_confirmed:
            # A confirmed booking cannot be silently replaced by a later LLM
            # tool call. The deterministic confirmation path owns it.
            return existing
        if existing and _same_booking(
            existing, member_id, provider_id, slot_id, procedure_code
        ):
            return existing
        _pending_bookings[session_id] = candidate
        return candidate


def is_explicit_booking_confirmation(text: str) -> bool:
    """Return true only for an allow-listed affirmative booking phrase."""
    normalized = re.sub(r"[^a-z0-9 ]", "", (text or "").lower())
    normalized = re.sub(r"\s+", " ", normalized).strip()
    allowed_patterns = (
        r"yes",
        r"yes please",
        r"confirm",
        r"confirm it",
        r"confirm that",
        r"confirm appointment",
        r"confirm that appointment",
        r"confirm this appointment",
        r"confirm the appointment",
        r"yes confirm",
        r"yes confirm it",
        r"yes confirm that",
        r"yes confirm that appointment",
        r"yes confirm this appointment",
        r"yes confirm appointment",
        r"yes confirm the appointment",
        r"book it",
        r"book that",
        r"book the appointment",
        r"yes book it",
        r"yes book that",
        r"yes book the appointment",
        r"go ahead",
        r"yes go ahead",
        r"go ahead and book it",
        r"go ahead and confirm",
        r"go ahead with that",
        r"that works",
    )
    return normalized in allowed_patterns


def is_first_slot_selection_request(text: str) -> bool:
    """Recognize a deterministic request that selects the earliest offered slot."""
    normalized = re.sub(r"[^a-z0-9 ]", "", (text or "").lower())
    normalized = re.sub(r"\s+", " ", normalized).strip()
    has_earliest_language = bool(
        re.search(r"\b(?:first|earliest|soonest|next available)\b", normalized)
    )
    has_appointment_context = bool(
        re.search(r"\b(?:slot|appointment|time|book|schedule)\b", normalized)
    )
    return has_earliest_language and has_appointment_context


def confirm_pending_booking(session_id: str | None) -> PendingBooking:
    """Set the explicit confirmation flag for an existing pending booking."""
    pending = get_pending_booking(session_id)
    if not pending:
        raise BookingConfirmationRequired(
            "Please select an appointment before confirming a booking."
        )
    confirmed = PendingBooking(
        **{**pending.as_dict(include_internal=True), "pending_booking_confirmed": True}
    )
    with _pending_lock:
        _pending_bookings[session_id] = confirmed
    return confirmed


def clear_pending_booking(session_id: str | None) -> None:
    if session_id:
        with _pending_lock:
            _pending_bookings.pop(session_id, None)


def require_confirmed_booking(
    session_id: str | None,
    member_id: int,
    provider_id: int,
    slot_id: int,
    procedure_code: str | None,
) -> PendingBooking:
    pending = get_pending_booking(session_id)
    if not pending:
        raise BookingConfirmationRequired(
            "Please select an appointment and explicitly confirm it first."
        )
    if not pending.pending_booking_confirmed:
        raise BookingConfirmationRequired(
            "Please explicitly confirm the selected appointment first."
        )
    if not _same_booking(
        pending, member_id, provider_id, slot_id, procedure_code
    ):
        raise BookingStateError("The booking details no longer match the selected appointment.")
    return pending


def execute_confirmed_booking(
    session_id: str,
    booking_function: Callable[[int, int, int, str | None], dict],
) -> dict:
    """Authorize exactly one existing booking function call after validation."""
    pending = get_pending_booking(session_id)
    if not pending:
        raise BookingConfirmationRequired(
            "Please select an appointment and explicitly confirm it first."
        )
    require_confirmed_booking(
        session_id,
        pending.member_id,
        pending.provider_id,
        pending.slot_id,
        pending.procedure_code,
    )

    token = _authorized_session.set(session_id)
    try:
        result = booking_function(
            pending.member_id,
            pending.provider_id,
            pending.slot_id,
            pending.procedure_code,
        )
    except Exception:
        # Keep the pending state for a safe retry or a future change-time flow.
        raise
    else:
        clear_pending_booking(session_id)
        return result
    finally:
        _authorized_session.reset(token)


def booking_execution_is_authorized() -> bool:
    """Only true while execute_confirmed_booking invokes the DB function."""
    return _authorized_session.get() is not None


def reset_pending_bookings_for_tests() -> None:
    """Clear in-memory state for isolated automated tests."""
    with _pending_lock:
        _pending_bookings.clear()
