"""User-safe error codes shared by HTTP handlers and the frontend."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


ERROR_MESSAGES = {
    "AUTH_FAILED": "We could not verify those details. Please try again.",
    "AUTH_LOCKED": "We could not verify you after several attempts. Please contact a representative.",
    "PROCEDURE_NOT_FOUND": "I could not identify that procedure. Please describe the service another way.",
    "PROCEDURE_AMBIGUOUS": "Please provide one more detail so I can identify the procedure.",
    "PROVIDER_NOT_FOUND": "That provider is no longer available. Please choose another provider.",
    "NO_SLOTS_AVAILABLE": "There are no current appointment times for that provider.",
    "BOOKING_CONFIRMATION_REQUIRED": "Please confirm the selected appointment first.",
    "SLOT_ALREADY_BOOKED": "That appointment time is no longer available. Please choose another time.",
    "RATE_LIMITED": "The benefits assistant is temporarily busy. Please try again shortly.",
    "LLM_PROVIDER_UNAVAILABLE": "The assistant is temporarily unavailable. Please try again shortly.",
    "DATABASE_ERROR": "I could not reach the benefits service. Please try again.",
    "AUTH_REQUIRED": "Please verify your membership before continuing.",
    "INVALID_ACTION": "That action is not available for the current conversation step.",
}


@dataclass
class SafeApplicationError(Exception):
    """An expected error that is safe to expose to a client."""

    code: str
    message: str | None = None
    status_code: int = 400

    def __post_init__(self) -> None:
        super().__init__(self.message or ERROR_MESSAGES.get(self.code, "Please try again."))

    @property
    def safe_message(self) -> str:
        return self.message or ERROR_MESSAGES.get(self.code, "Please try again.")


def error_payload(code: str, message: str | None = None) -> dict[str, dict[str, str]]:
    return {
        "error": {
            "code": code,
            "message": message or ERROR_MESSAGES.get(code, "Please try again."),
        }
    }


def error_from_http_detail(detail: Any, status_code: int) -> tuple[str, str]:
    if isinstance(detail, dict):
        return str(detail.get("code") or "REQUEST_FAILED"), str(
            detail.get("message") or ERROR_MESSAGES.get("REQUEST_FAILED", "Please try again.")
        )
    if isinstance(detail, str):
        return (
            "VALIDATION_ERROR" if status_code == 422 else "REQUEST_FAILED",
            detail,
        )
    return "REQUEST_FAILED", "Please try again."
