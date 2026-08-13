"""Structured application state for one voice-agent conversation.

The LangGraph checkpoint remains useful for conversational context, but safety-
relevant workflow state belongs here so the application can route and render
without asking the model to rediscover it.
"""

from __future__ import annotations

from collections.abc import Mapping
from threading import RLock
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from insurance_faq import GENERAL_INSURANCE_FAQ, MEMBER_BENEFITS


CURRENT_STEPS = (
    "verify",
    "understand_need",
    "coverage",
    "choose_provider",
    "pick_time",
    "confirm",
    "complete",
    "emergency",
)


class AgentSessionState(BaseModel):
    """Non-sensitive workflow state persisted in ``conversation_sessions``."""

    model_config = ConfigDict(extra="ignore")

    session_id: str
    authenticated: bool = False
    member_id: int | None = None
    current_intent: str | None = "auth"

    symptom: str | None = None
    specialty: str | None = None
    procedure_code: str | None = None
    pending_procedure_clarification: bool = False
    pending_procedure_intent: str | None = None
    city: str | None = None

    selected_provider_id: int | None = None
    selected_provider_name: str | None = None
    provider_options: list[dict[str, Any]] = Field(default_factory=list)
    selected_slot_id: int | None = None
    selected_slot_datetime: str | None = None

    coverage_checked: bool = False
    pending_booking: bool = False
    pending_booking_confirmed: bool = False
    last_tool_name: str | None = None
    auth_stage: str | None = "awaiting_ssn"
    current_step: str = "verify"
    last_appointment_id: int | None = None
    last_insurance_faq_concept: str | None = None


_state_cache: dict[str, AgentSessionState] = {}
_state_lock = RLock()


def _copy(state: AgentSessionState) -> AgentSessionState:
    return state.model_copy(deep=True)


def default_session_state(session_id: str) -> AgentSessionState:
    """Create the state required for a new unauthenticated session."""
    return AgentSessionState(session_id=session_id)


def has_session_state(session_id: str) -> bool:
    with _state_lock:
        return session_id in _state_cache


def load_session_state(
    session_id: str,
    persisted: Mapping[str, Any] | None = None,
) -> AgentSessionState:
    """Load cached state, or hydrate it once from a JSON-compatible mapping."""
    with _state_lock:
        cached = _state_cache.get(session_id)
        if cached is not None:
            return _copy(cached)

        payload = dict(persisted or {})
        payload["session_id"] = session_id
        state = AgentSessionState.model_validate(payload)
        _state_cache[session_id] = state
        return _copy(state)


def get_session_state(session_id: str) -> AgentSessionState:
    """Return state, creating the standard unauthenticated default if needed."""
    return load_session_state(session_id)


def save_session_state(state: AgentSessionState) -> AgentSessionState:
    """Replace cached state and return an isolated copy."""
    validated = AgentSessionState.model_validate(state.model_dump())
    with _state_lock:
        _state_cache[validated.session_id] = validated
        return _copy(validated)


def update_session_state(
    session_id: str,
    **changes: Any,
) -> AgentSessionState:
    """Apply validated changes to one session state object."""
    current = get_session_state(session_id)
    updated = current.model_copy(update=changes)
    return save_session_state(updated)


def state_to_dict(state: AgentSessionState) -> dict[str, Any]:
    """Return the JSON-compatible persistence form."""
    return state.model_dump(mode="json")


def clear_session_state(session_id: str) -> None:
    with _state_lock:
        _state_cache.pop(session_id, None)


def clear_pending_booking(session_id: str) -> AgentSessionState:
    """Clear only pending appointment selection while keeping authentication."""
    current = get_session_state(session_id)
    return save_session_state(current.model_copy(update={
        "pending_booking": False,
        "pending_booking_confirmed": False,
        "selected_slot_id": None,
        "selected_slot_datetime": None,
        "current_step": "pick_time" if current.authenticated else "verify",
    }))


def reset_session_states_for_tests() -> None:
    with _state_lock:
        _state_cache.clear()


def apply_turn_result(
    state: AgentSessionState,
    *,
    intent: str,
    current_step: str,
    user_text: str,
    tool_results: list[dict[str, Any]],
    pending_booking: Mapping[str, Any] | None = None,
    faq_concept: str | None = None,
) -> AgentSessionState:
    """Advance state from deterministic routing and completed tool results."""
    updated = state.model_copy(
        update={
            "current_intent": intent,
            "current_step": current_step,
        }
    )

    if intent not in {"auth", GENERAL_INSURANCE_FAQ, MEMBER_BENEFITS}:
        # Do not let a terminology topic leak into an unrelated later turn;
        # authentication is the one exception because it may sit between the
        # public definition and the member-specific follow-up.
        updated.last_insurance_faq_concept = None

    if intent == "symptom_routing" and user_text.strip():
        updated.symptom = user_text.strip()

    if faq_concept:
        # Preserve the last explained concept so a natural follow-up such as
        # "How much is mine?" can be escalated to member benefits.
        updated.last_insurance_faq_concept = faq_concept

    if pending_booking:
        updated.pending_booking = bool(pending_booking.get("pending_booking", True))
        updated.pending_booking_confirmed = bool(
            pending_booking.get("pending_booking_confirmed", False)
        )
        updated.selected_provider_id = pending_booking.get("provider_id")
        updated.selected_provider_name = pending_booking.get("provider_name")
        updated.selected_slot_id = pending_booking.get("slot_id")
        updated.selected_slot_datetime = pending_booking.get("slot_datetime")
        updated.procedure_code = pending_booking.get("procedure_code")

    for item in tool_results:
        tool_name = item.get("tool")
        result = item.get("result")
        args = item.get("args") or {}
        updated.last_tool_name = tool_name

        if tool_name == "authenticate_member" and isinstance(result, dict):
            if result.get("authenticated"):
                updated.authenticated = True
                try:
                    updated.member_id = int(result["member_id"])
                except (KeyError, TypeError, ValueError):
                    pass
                updated.auth_stage = "complete"
                updated.current_intent = None
                updated.current_step = "understand_need"
            else:
                updated.authenticated = False
                updated.auth_stage = "awaiting_ssn"
                updated.current_intent = "auth"
                updated.current_step = "verify"

        if tool_name == "match_specialist" and isinstance(result, dict):
            updated.specialty = result.get("specialty")
            updated.current_step = "understand_need"

        if tool_name == "resolve_procedure_alias" and isinstance(result, dict):
            if result.get("matched") and result.get("procedure_code"):
                updated.procedure_code = result.get("procedure_code")
                updated.pending_procedure_clarification = False
                updated.pending_procedure_intent = None
            else:
                updated.pending_procedure_clarification = True
                updated.pending_procedure_intent = (
                    intent
                    if intent in {"coverage_check", "cost_estimate"}
                    else "coverage_check"
                )
            updated.current_step = "coverage"

        if tool_name == "find_innetwork_providers":
            updated.city = args.get("city") or updated.city
            if isinstance(result, list):
                # Search results are choices, never an implicit selection.
                # Keep only display-safe provider fields in persisted state.
                updated.provider_options = [
                    {
                        key: provider.get(key)
                        for key in (
                            "provider_id",
                            "name",
                            "specialty",
                            "city",
                            "address",
                            "is_optum",
                        )
                        if key in provider
                    }
                    for provider in result
                    if isinstance(provider, Mapping)
                ]
                updated.selected_provider_id = None
                updated.selected_provider_name = None
                updated.selected_slot_id = None
                updated.selected_slot_datetime = None
                updated.pending_booking = False
                updated.pending_booking_confirmed = False
            updated.current_step = "choose_provider"

        if tool_name == "get_available_slots" and isinstance(result, list):
            updated.provider_options = []
            updated.selected_provider_id = args.get("provider_id") or updated.selected_provider_id
            updated.selected_provider_name = args.get("provider_name") or updated.selected_provider_name
            updated.current_step = "pick_time"

        if tool_name in {"check_coverage", "estimate_cost"}:
            updated.coverage_checked = True
            updated.procedure_code = args.get("procedure_code") or updated.procedure_code
            updated.pending_procedure_clarification = False
            updated.pending_procedure_intent = None
            updated.current_step = "coverage"

        if tool_name == "book_appointment" and isinstance(result, dict):
            if result.get("status") == "scheduled":
                updated.pending_booking = False
                updated.pending_booking_confirmed = False
                updated.last_appointment_id = result.get("appointment_id")
                updated.current_step = "complete"
            elif result.get("status") in {"confirmation_required", "booking_rejected"}:
                updated.pending_booking = True
                updated.pending_booking_confirmed = False
                updated.current_step = "confirm"

    if (
        not updated.authenticated
        and intent not in {"emergency", GENERAL_INSURANCE_FAQ}
    ):
        updated.auth_stage = updated.auth_stage or "awaiting_ssn"
        updated.current_intent = "auth"
        updated.current_step = "verify"

    return AgentSessionState.model_validate(updated.model_dump())
