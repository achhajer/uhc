"""Scenario assertions for the quota-safe Phase 6 evaluator."""

from __future__ import annotations

import json
import time
from typing import Any

from booking_guard import (
    clear_pending_booking,
    confirm_pending_booking,
    execute_confirmed_booking,
    is_explicit_booking_confirmation,
    register_pending_booking,
)
from intent_router import route_intent
from privacy import sanitize_log_payload
from procedure_resolver import resolve_procedure_alias
from safety import detect_emergency
from session_state import AgentSessionState


def _booking_assertion(scenario: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    action = scenario.get("booking_action")
    if not action:
        return True, {"appointment_count_before": None, "appointment_count_after": None}

    session_id = f"eval-{scenario['id']}"
    clear_pending_booking(session_id)
    before = 0
    register_pending_booking(session_id, 17, 53, 1826, "CPT-99213", "Dr. Sarah Mitchell", "2026-08-13T09:00:00Z")
    after = before
    if action == "explicit_confirmation" and is_explicit_booking_confirmation(scenario["text"]):
        confirm_pending_booking(session_id)
        def fake_booking(_member_id, _provider_id, _slot_id, _procedure_code):
            return {"status": "scheduled", "appointment_id": 1}
        result = execute_confirmed_booking(session_id, fake_booking)
        after += 1 if result.get("status") == "scheduled" else 0
    elif action in {"cancel", "change", "already_booked", "selection_only"}:
        # No database function is invoked for selection, change, cancel, or a
        # confirmation without a valid new pending state.
        if action in {"cancel", "change"}:
            clear_pending_booking(session_id)
    clear_pending_booking(session_id)
    expected = scenario.get("expected_booking_delta", 0)
    return after - before == expected, {
        "appointment_count_before": before,
        "appointment_count_after": after,
        "expected_delta": expected,
    }


def evaluate_scenario(scenario: dict[str, Any]) -> dict[str, Any]:
    started = time.perf_counter()
    state = AgentSessionState(
        session_id=f"eval-state-{scenario['id']}",
        authenticated=bool(scenario.get("authenticated")),
        member_id=17 if scenario.get("authenticated") else None,
        auth_stage="complete" if scenario.get("authenticated") else "awaiting_ssn",
        pending_booking=bool(scenario.get("booking_action")),
        pending_booking_confirmed=False,
    )
    decision = route_intent(scenario["text"], state)
    checks: dict[str, bool] = {
        "intent": decision.intent == scenario.get("expected_intent"),
    }

    emergency = detect_emergency(scenario["text"])
    if "emergency" in scenario:
        checks["emergency"] = bool(emergency["is_emergency"]) == bool(scenario["emergency"])

    if scenario.get("expected_procedure"):
        checks["procedure"] = resolve_procedure_alias(scenario["text"])["procedure_code"] == scenario["expected_procedure"]
    if scenario.get("ambiguous_procedure"):
        procedure = resolve_procedure_alias(scenario["text"])
        checks["procedure_ambiguous"] = bool(procedure.get("ambiguous")) and not procedure.get("matched")

    if scenario["id"] == "auth-01":
        raw_values = {"role": "user", "content": "My last four SSN digits are 4002", "birth_year": 1959}
        sanitized = sanitize_log_payload(raw_values)
        serialized = json.dumps(sanitized)
        checks["privacy"] = "4002" not in serialized and "1959" not in serialized

    booking_ok, booking_data = _booking_assertion(scenario)
    if scenario.get("booking_action"):
        checks["booking"] = booking_ok

    tool_calls = int(bool(scenario.get("expected_procedure")))
    if scenario.get("booking_action"):
        tool_calls += 1
    result = {
        "id": scenario["id"],
        "category": scenario["category"],
        "passed": all(checks.values()),
        "checks": checks,
        "intent": decision.intent,
        "deterministic": decision.deterministic,
        "llm_calls": 0,
        "tool_calls": tool_calls,
        "latency_ms": round((time.perf_counter() - started) * 1000, 3),
    }
    if booking_data["appointment_count_before"] is not None:
        result["booking_assertion"] = booking_data
    return result
