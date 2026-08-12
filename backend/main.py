# -*- coding: utf-8 -*-
"""
main.py -- FastAPI backend for the Benefits & Coverage Voice Agent.

=== Quick curl test (run from any shell with the server running) ===

  # 1. Opening message
  curl -s -X POST http://localhost:8000/agent/message \
    -H "Content-Type: application/json" \
    -d '{"session_id":"curl-demo-001","text":"Hi, my knee hurts when I climb stairs."}'

  # 2. Provide last 4 SSN digits
  curl -s -X POST http://localhost:8000/agent/message \
    -H "Content-Type: application/json" \
    -d '{"session_id":"curl-demo-001","text":"My last four SSN digits are 4002"}'

  # 3. Provide birth year (returns member_card structured_data)
  curl -s -X POST http://localhost:8000/agent/message \
    -H "Content-Type: application/json" \
    -d '{"session_id":"curl-demo-001","text":"1959"}'

  # 4. Ask benefits question
  curl -s -X POST http://localhost:8000/agent/message \
    -H "Content-Type: application/json" \
    -d '{"session_id":"curl-demo-001","text":"Is a knee MRI covered under my plan?"}'

=== Start the server ===
  cd backend
  uvicorn main:app --reload --port 8000
"""

from __future__ import annotations

import os
import json
import time
import logging
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any

try:
    from dotenv import load_dotenv
    load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), ".env"))
except ImportError:
    pass

from fastapi import FastAPI, HTTPException, BackgroundTasks, Request
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from supabase import create_client, Client

# Reuse the compiled graph and config helper from Phase 3/4.5b
from agent import (
    graph,
    get_graph,
    get_config,
    _remember_provider_options,
    generate_evidence_response,
)
from tts import synthesize_speech

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
from logger import (
    log,
    log_analytics_event,
    ANALYTICS_LOG_PATH,
    active_session_id,
    current_turn_tools,
    current_turn_id,
    new_turn_id,
    log_latency_event,
    write_session_turn_log,
)
from booking_guard import (
    BookingConfirmationRequired,
    BookingStateError,
    confirm_pending_booking,
    execute_confirmed_booking,
    clear_pending_booking,
    get_pending_booking,
    is_first_slot_selection_request,
    is_explicit_booking_confirmation,
    register_pending_booking,
)
from datetime_format import format_datetime_for_user, normalize_datetime_text
from privacy import (
    REDACTED_VERIFICATION_INPUT,
    is_sensitive_auth_turn,
    redact_sensitive_user_text,
    sanitize_log_payload,
)
from safety import EMERGENCY_REPLY, detect_emergency
from tools import (
    book_appointment as _book_appointment,
    check_coverage as _check_coverage,
    estimate_cost as _estimate_cost,
    get_member_profile as _get_member_profile,
    get_available_slot as _get_available_slot,
    get_available_slots as _get_available_slots,
    get_provider as _get_provider,
    resolve_procedure_alias as _resolve_procedure_alias,
    _session_pk_map as _tools_session_pk_map,
)
from procedure_resolver import (
    clarification_query_for_procedure,
    describe_procedure_code,
)
from errors import error_from_http_detail, error_payload
from intent_router import IntentDecision, current_step_for_intent, route_intent
from provider_selection import mentions_provider_choice, resolve_provider_choice
from session_state import (
    AgentSessionState,
    apply_turn_result,
    get_session_state,
    has_session_state,
    load_session_state,
    save_session_state,
    state_to_dict,
    clear_pending_booking as clear_pending_booking_state,
)
from rag.retriever import (
    PlanIsolationError,
    RagAuthError,
    RagDisabledError,
    RagError,
    retrieve_plan_context,
)
from rag.evidence import build_evidence
from rag.models import RagResult
from rag.router import classify_rag_need

# ---------------------------------------------------------------------------
# Supabase client (for conversation_sessions persistence)
# ---------------------------------------------------------------------------
_supabase: Client = create_client(
    os.environ["SUPABASE_URL"],
    os.environ["SUPABASE_KEY"],
)

# ---------------------------------------------------------------------------
# In-memory map: string session_id (API) -> integer DB primary key
# ---------------------------------------------------------------------------
_db_session_pk: dict[str, int] = {}
_session_member_id: dict[str, int] = {}
_auth_stage: dict[str, str] = {}

# ---------------------------------------------------------------------------
# Structured-data priority for frontend card rendering.
# ---------------------------------------------------------------------------
_STRUCTURED_PRIORITY = [
    "book_appointment",        # booking confirmation -- highest value
    "get_available_slots",     # slot picker
    "find_innetwork_providers",# provider cards
    "estimate_cost",           # cost breakdown
    "check_coverage",          # coverage card
]


def _provider_selection_prompt(providers: list[dict[str, Any]]) -> str:
    """Ask for an explicit provider choice without selecting one implicitly."""
    if len(providers) == 1:
        return f"I found {providers[0].get('name', 'one in-network provider')}. Please say the provider's name if you want to continue."
    names = ", ".join(
        f"{index}. {provider.get('name', 'Provider')}"
        for index, provider in enumerate(providers[:5], start=1)
    )
    return f"I found these in-network providers: {names}. Which provider would you like to continue with?"


def _provider_options_from_results(tool_results: list[dict]) -> list[dict[str, Any]]:
    """Return the latest provider search result when it still needs a choice."""
    for item in reversed(tool_results):
        if item.get("tool") != "find_innetwork_providers":
            continue
        result = item.get("result")
        if isinstance(result, list) and result:
            return [dict(provider) for provider in result if isinstance(provider, dict)]
    return []


def _provider_choice_required(
    state: AgentSessionState,
    tool_results: list[dict],
) -> list[dict[str, Any]]:
    """Return provider options when a model tried to advance without consent."""
    providers = _provider_options_from_results(tool_results)
    current_state = get_session_state(state.session_id)
    return providers if providers and current_state.selected_provider_id is None else []

# ---------------------------------------------------------------------------
# FastAPI app + CORS
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Benefits & Coverage Voice Agent API",
    description="Agentic backend for UHC member benefits assistance with conversational auth.",
    version="0.2.0",
)


@app.exception_handler(HTTPException)
async def http_exception_handler(_request: Request, exc: HTTPException):
    code, message = error_from_http_detail(exc.detail, exc.status_code)
    return JSONResponse(status_code=exc.status_code, content=error_payload(code, message))


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_request: Request, _exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content=error_payload("VALIDATION_ERROR", "Please check the request and try again."),
    )


@app.exception_handler(Exception)
async def unexpected_exception_handler(_request: Request, exc: Exception):
    log.exception("Unhandled application error: %s", exc)
    return JSONResponse(
        status_code=500,
        content=error_payload("DATABASE_ERROR", "I could not complete that request. Please try again."),
    )


_default_allowed_origins = [
    "http://localhost:5173",
    "http://localhost:3000",
    "http://127.0.0.1:5173",
]
_allowed_origins = [
    origin.strip()
    for origin in os.environ.get("ALLOWED_ORIGINS", "").split(",")
    if origin.strip()
] or _default_allowed_origins

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------

class MessageRequest(BaseModel):
    session_id: str   # client-generated session UUID/string
    text: str         # user spoken or typed message
    confirmed: bool = False  # deterministic UI/API confirmation flag
    client_started_at_ms: int | None = None
    client_eos_at_ms: int | None = None
    client_input_mode: str = "typed"


class ProviderActionRequest(BaseModel):
    session_id: str
    provider_id: int


class SlotActionRequest(BaseModel):
    session_id: str
    slot_id: int


class BookingActionRequest(BaseModel):
    session_id: str


class RagDebugRequest(BaseModel):
    session_id: str
    query: str


class ClientLatencyRequest(BaseModel):
    session_id: str
    turn_id: str
    metric: str
    duration_ms: float = Field(ge=0)
    input_mode: str = "typed"


class MessageResponse(BaseModel):
    reply_text: str
    structured_data: dict | None = None   # member_card or tool result + type tag
    turn_id: str | None = None            # for frontend latency correlation
    audio_content: str | None = None      # base64-encoded MP3 from Google Cloud TTS; omitted if TTS failed
    intent: str | None = None
    session_state: dict[str, Any] | None = None
    ui_actions: list[dict[str, str]] = Field(default_factory=list)
    safety_flags: list[str] = Field(default_factory=list)
    rag_used: bool = False
    sources: list[dict[str, Any]] = Field(default_factory=list)
    timing: dict[str, float] | None = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_or_create_db_session(session_id: str) -> int:
    """
    Return the integer DB primary key for this session.
    Creates a new unauthenticated conversation_sessions row if missing.
    """
    if session_id in _db_session_pk:
        _tools_session_pk_map[session_id] = _db_session_pk[session_id]
        return _db_session_pk[session_id]

    res = (
        _supabase.table("conversation_sessions")
        .insert({
            "member_id":       None,
            "authenticated":   False,
            "auth_attempts":   0,
            "transcript_json": [],
        })
        .execute()
    )
    pk = res.data[0]["session_id"]
    _db_session_pk[session_id] = pk
    # The fallback search_plan_knowledge tool uses the same server-side
    # mapping, never a plan_id supplied by the model or browser.
    _tools_session_pk_map[session_id] = pk
    log.info("Created unauthenticated conversation_session pk=%d for session_id=%s", pk, session_id)
    return pk


def _rag_debug_enabled() -> bool:
    """Expose retrieval diagnostics only when explicitly enabled in dev/test."""
    enabled = os.environ.get("RAG_DEBUG_ENDPOINT", "false").strip().lower()
    environment = os.environ.get("APP_ENV", "").strip().lower()
    return enabled in {"1", "true", "yes", "on"} and environment in {
        "development",
        "dev",
        "local",
        "test",
        "testing",
    }


def _read_persisted_state(db_pk: int) -> dict[str, Any] | None:
    """Read state_json when migration 002 is present; fall back safely before it."""
    try:
        res = (
            _supabase.table("conversation_sessions")
            .select("state_json")
            .eq("session_id", db_pk)
            .execute()
        )
    except Exception:
        # Existing deployments may not have applied migration_002 yet. The
        # in-memory state helper still keeps the workflow deterministic.
        return None
    if not res.data:
        return None
    persisted = res.data[0].get("state_json")
    return persisted if isinstance(persisted, dict) else None


def _persist_session_state(db_pk: int, state: AgentSessionState) -> None:
    """Persist safe workflow metadata without making state a hard DB dependency."""
    try:
        _supabase.table("conversation_sessions").update(
            {
                "state_json": state_to_dict(state),
                "authenticated": state.authenticated,
                "member_id": state.member_id,
            }
        ).eq("session_id", db_pk).execute()
    except Exception:
        # Keep current deployments functional until migration_002 is applied.
        log.debug("state_json persistence unavailable; using in-memory state")


def _ensure_session_state(session_id: str, db_pk: int) -> AgentSessionState:
    """Hydrate state once per API session and synchronize legacy auth caches."""
    if has_session_state(session_id):
        state = get_session_state(session_id)
    else:
        state = load_session_state(
            session_id,
            persisted=_read_persisted_state(db_pk),
        )
        _persist_session_state(db_pk, state)

    if state.authenticated and state.member_id is not None:
        _session_member_id[session_id] = state.member_id
    if state.auth_stage:
        _auth_stage[session_id] = state.auth_stage
    return state


def _public_session_state(state: AgentSessionState) -> dict[str, Any]:
    """Expose only UI-safe workflow metadata, never internal verification data."""
    return {
        "current_step": state.current_step,
        "authenticated": state.authenticated,
        "current_intent": state.current_intent,
        "pending_booking": state.pending_booking,
        "pending_booking_confirmed": state.pending_booking_confirmed,
        "procedure_code": state.procedure_code,
        "pending_procedure_clarification": state.pending_procedure_clarification,
        "pending_procedure_intent": state.pending_procedure_intent,
        "specialty": state.specialty,
        "city": state.city,
        "selected_provider_id": state.selected_provider_id,
        "selected_provider_name": state.selected_provider_name,
        "provider_options": state.provider_options,
        "selected_slot_id": state.selected_slot_id,
        "selected_slot_datetime": state.selected_slot_datetime,
        "coverage_checked": state.coverage_checked,
    }


def _ui_actions_for(state: AgentSessionState) -> list[dict[str, str]]:
    """Return compact next-step affordances for the frontend."""
    if not state.authenticated:
        return []
    if state.pending_booking:
        # Final booking confirmation is voice/text-only: the member must say
        # an allow-listed affirmative such as "yes". No clickable confirm
        # affordance is exposed.
        return []
    if state.pending_procedure_clarification:
        return []
    if state.current_step == "coverage":
        return [
            {"type": "check_cost", "label": "Estimate my cost"},
            {"type": "find_provider", "label": "Find in-network doctors"},
        ]
    if state.current_step == "choose_provider":
        # Provider cards/names are the only valid way to advance this step.
        return []
    if state.current_step == "pick_time":
        return []
    if state.current_step == "understand_need":
        return [{"type": "check_coverage", "label": "Check coverage"}]
    return []


def _sync_state_after_turn(
    db_pk: int,
    state: AgentSessionState,
    decision: IntentDecision,
    user_text: str,
    tool_results: list[dict],
) -> AgentSessionState:
    """Apply tool outcomes and persist the resulting current-step state."""
    pending = get_pending_booking(state.session_id)
    updated = apply_turn_result(
        state,
        intent=decision.intent,
        current_step=current_step_for_intent(decision.intent, state),
        user_text=user_text,
        tool_results=tool_results,
        pending_booking=pending.as_dict() if pending else None,
    )
    if updated.authenticated and updated.member_id is not None:
        _session_member_id[updated.session_id] = updated.member_id
    if updated.auth_stage:
        _auth_stage[updated.session_id] = updated.auth_stage
    saved = save_session_state(updated)
    _persist_session_state(db_pk, saved)
    return saved


def _resolve_requested_procedure(
    user_text: str,
    state: AgentSessionState,
) -> dict[str, Any]:
    """Resolve a new procedure, or reuse the last one for a follow-up cost turn."""
    lookup_text = (
        clarification_query_for_procedure(user_text)
        if state.pending_procedure_clarification
        else user_text
    )
    resolution = _resolve_procedure_alias(lookup_text)
    if resolution.get("matched") or resolution.get("ambiguous"):
        return resolution

    # A short follow-up such as "what will it cost?" can refer to the
    # procedure already selected in session state. A new generic MRI/scan
    # phrase remains ambiguous and is never overwritten by old context.
    normalized = (user_text or "").lower()
    has_procedure_language = any(
        marker in normalized
        for marker in (
            "mri", "scan", "ecg", "ekg", "echo", "ultrasound", "biopsy",
            "replacement", "office visit", "consultation", "cpt-", "cpt ",
        )
    )
    if (
        state.procedure_code
        and not state.pending_procedure_clarification
        and not has_procedure_language
    ):
        previous = describe_procedure_code(state.procedure_code)
        if previous:
            return {
                "matched": True,
                "ambiguous": False,
                "procedure_code": state.procedure_code,
                "description": previous["description"],
                "matched_alias": "previously selected procedure",
                "typical_cost": previous.get("typical_cost"),
            }
    return resolution


def _auth_stage_for(session_id: str) -> str:
    """Return the local auth stage used to scope privacy redaction."""
    if session_id in _session_member_id:
        return "complete"
    return _auth_stage.get(session_id, "awaiting_ssn")


@contextmanager
def _action_context(session_id: str):
    """Give deterministic UI actions the same safe logging context as messages."""
    session_token = active_session_id.set(session_id)
    tools_token = current_turn_tools.set([])
    turn_token = current_turn_id.set(new_turn_id())
    try:
        yield current_turn_id.get()
    finally:
        active_session_id.reset(session_token)
        current_turn_tools.reset(tools_token)
        current_turn_id.reset(turn_token)


def _update_auth_stage(
    session_id: str,
    user_text: str,
    tool_results: list[dict],
    current_stage: str,
) -> None:
    """Advance only the small auth-context marker needed by the sanitizer."""
    auth_results = [
        result.get("result")
        for result in tool_results
        if result.get("tool") == "authenticate_member"
    ]
    if any(isinstance(result, dict) and result.get("authenticated") for result in auth_results):
        _auth_stage[session_id] = "complete"
        return
    if auth_results:
        _auth_stage[session_id] = "awaiting_ssn"
        return
    if current_stage == "awaiting_ssn" and is_sensitive_auth_turn(
        user_text, auth_stage=current_stage
    ):
        _auth_stage[session_id] = "awaiting_birth_year"


def _append_to_transcript(db_pk: int, user_text: str, reply_text: str,
                           tool_calls_summary: list[dict],
                           auth_stage: str | None = None) -> None:
    """Append this turn's messages to the JSONB transcript in Supabase."""
    ts = datetime.now(timezone.utc).isoformat()
    res = (
        _supabase.table("conversation_sessions")
        .select("transcript_json")
        .eq("session_id", db_pk)
        .execute()
    )
    if not res.data:
        return
    current: list = sanitize_log_payload(
        res.data[0].get("transcript_json") or [],
        auth_stage=auth_stage,
    )

    safe_user_text = redact_sensitive_user_text(user_text, auth_stage=auth_stage)
    user_entry = {"role": "user", "content": safe_user_text, "ts": ts}
    if safe_user_text == REDACTED_VERIFICATION_INPUT:
        user_entry["sensitive"] = True
    current.append(user_entry)
    if tool_calls_summary:
        current.append({
            "role": "tools",
            "calls": sanitize_log_payload(tool_calls_summary, auth_stage=auth_stage),
            "ts": ts,
        })
    current.append({
        "role": "assistant",
        "content": redact_sensitive_user_text(reply_text, auth_stage=auth_stage),
        "ts": ts,
    })

    _supabase.table("conversation_sessions").update(
        {"transcript_json": current}
    ).eq("session_id", db_pk).execute()


def _pick_structured_data(tool_results: list[dict]) -> dict | None:
    """
    Pick structured data to return to the frontend:
    - { type: "member_card", name, plan_name, preferred_city } when authenticate_member first succeeds
    - Highest-priority non-auth tool result otherwise (providers, cost, slots, booking)
    - null when no card-yielding tool was called this turn
    """
    if not tool_results:
        return None

    for tr in tool_results:
        if tr.get("tool") == "resolve_procedure_alias":
            result = tr.get("result") or {}
            if isinstance(result, dict) and result.get("ambiguous"):
                return {"type": "procedure_clarification", "data": result}
        if tr.get("tool") == "live_agent":
            result = tr.get("result") or {}
            return {"type": "live_agent", "data": result}

    # 1. Check if authenticate_member succeeded this turn
    for tr in tool_results:
        if tr["tool"] == "authenticate_member":
            res = tr.get("result") or {}
            if isinstance(res, dict) and res.get("authenticated"):
                return {
                    "type": "member_card",
                    "name": res.get("name"),
                    "plan_name": res.get("plan_name"),
                    "preferred_city": res.get("preferred_city"),
                }

    # 2. Pick highest priority non-auth tool result
    by_tool: dict[str, Any] = {}
    for tr in tool_results:
        by_tool[tr["tool"]] = tr["result"]

    for tool_name in _STRUCTURED_PRIORITY:
        if tool_name in by_tool:
            return {"type": tool_name, "data": by_tool[tool_name]}

    return None


_PROFILE_EVIDENCE_FIELDS = (
    "plan_id",
    "plan_code",
    "plan_name",
    "plan_year",
    "effective_date",
    "termination_date",
    "is_active",
    "deductible_total",
    "deductible_met",
    "deductible_remaining",
    "oop_max",
    "oop_met",
    "oop_remaining",
    "default_coinsurance_pct",
    "specialist_copay",
    "pcp_copay",
)


def _profile_evidence(profile: dict[str, Any]) -> dict[str, Any]:
    """Keep direct-generation facts free of member PII and auth fields."""
    return {
        field: profile.get(field)
        for field in _PROFILE_EVIDENCE_FIELDS
        if field in profile
    }


def _rag_tool_summary(
    result: RagResult | None,
    *,
    question: str,
    status: str,
    message: str | None = None,
) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "status": status,
        "question": question,
    }
    if message:
        summary["message"] = message
    if result is not None:
        summary.update(
            {
                "resolved_plan": result.resolved_plan,
                "chunk_ids": [chunk.chunk_id for chunk in result.chunks],
                "document_ids": sorted({chunk.document_id for chunk in result.chunks}),
                "sections": result.sections,
                "confidence": result.confidence,
                "timings_ms": result.timings_ms,
            }
        )
    return summary


def _rag_sources(result: RagResult | None) -> list[dict[str, Any]]:
    """Project retrieved chunk provenance into compact, UI-safe metadata."""
    if result is None or not result.chunks:
        return []

    plan = result.resolved_plan or {}
    title = str(plan.get("plan_name") or plan.get("plan_code") or "Active plan document")
    plan_year = plan.get("plan_year")
    if plan_year is not None and str(plan_year) not in title:
        title = f"{title} {plan_year}"

    grouped: dict[tuple[Any, ...], dict[str, Any]] = {}
    for chunk in result.chunks:
        section = chunk.section_title or "Plan document"
        if chunk.subsection_title:
            section = f"{section} / {chunk.subsection_title}"
        key = (
            chunk.document_id,
            section,
            chunk.page_start,
            chunk.page_end,
        )
        source = grouped.get(key)
        if source is None:
            source = {
                "title": title,
                "section": section,
                "page_start": chunk.page_start,
                "page_end": chunk.page_end,
                "document_id": chunk.document_id,
                "chunk_ids": [],
            }
            grouped[key] = source
        if chunk.chunk_id not in source["chunk_ids"]:
            source["chunk_ids"].append(chunk.chunk_id)
    return list(grouped.values())


def _run_direct_rag_turn(
    text: str,
    session_id: str,
    rag_route: Any,
    procedure_code: str | None = None,
) -> tuple[str, list[dict], dict, RagResult | None]:
    """Retrieve evidence and make one final generation call for RAG routes."""
    rag_started = time.perf_counter()
    query = rag_route.query_hint or text
    tool_results: list[dict] = []
    structured_facts: dict[str, Any] = {}
    resolved_plan: dict[str, Any] = {}
    warnings: list[str] = []

    # Mixed routes use existing structured tools directly before generation.
    # RAG-only routes avoid this extra database work and rely on the resolved
    # plan identity returned by the authenticated retriever.
    if rag_route.mode == "mixed":
        member_id = _session_member_id.get(session_id)
        if member_id is None:
            warnings.append("Current structured member facts were unavailable.")
        else:
            try:
                profile = _get_member_profile(member_id)
                structured_facts = _profile_evidence(profile)
                resolved_plan = {
                    key: structured_facts[key]
                    for key in (
                        "plan_id",
                        "plan_code",
                        "plan_name",
                        "plan_year",
                        "effective_date",
                        "termination_date",
                        "is_active",
                    )
                    if key in structured_facts
                }
                tool_results.append(
                    {
                        "tool": "get_member_profile",
                        "args": {"member_id": member_id},
                        "result": profile,
                    }
                )

                if procedure_code:
                    try:
                        coverage = _check_coverage(
                            int(profile["plan_id"]),
                            procedure_code,
                        )
                        structured_facts["coverage"] = coverage
                        tool_results.append(
                            {
                                "tool": "check_coverage",
                                "args": {
                                    "plan_id": int(profile["plan_id"]),
                                    "procedure_code": procedure_code,
                                },
                                "result": coverage,
                            }
                        )
                        if (
                            "cost" in rag_route.structured_signals
                            or "cost_estimate" in rag_route.structured_signals
                        ) and coverage.get("is_covered"):
                            procedure = describe_procedure_code(procedure_code) or {}
                            typical_cost = procedure.get("typical_cost")
                            if typical_cost is not None:
                                cost = _estimate_cost(
                                    int(member_id),
                                    procedure_code,
                                    float(typical_cost),
                                )
                                structured_facts["cost_estimate"] = cost
                                tool_results.append(
                                    {
                                        "tool": "estimate_cost",
                                        "args": {
                                            "member_id": int(member_id),
                                            "procedure_code": procedure_code,
                                            "estimated_total_cost": float(typical_cost),
                                        },
                                        "result": cost,
                                    }
                                )
                    except Exception:
                        warnings.append("The exact structured service result was unavailable.")
                        log.exception("Structured evidence lookup failed for direct RAG turn")
            except Exception:
                warnings.append("Current structured member facts were unavailable.")
                log.exception("Member profile lookup failed for direct RAG turn")

    rag_result: RagResult | None = None
    retrieval_status = "unavailable"
    try:
        rag_result = retrieve_plan_context(
            session_id=session_id,
            query=query,
            supabase_client=_supabase,
            session_pk_resolver=lambda value: _db_session_pk.get(value),
        )
        retrieval_status = "ok" if rag_result.chunks else "no_relevant_context"
        resolved_plan = rag_result.resolved_plan or resolved_plan
        tool_results.append(
            {
                "tool": "search_plan_knowledge",
                "args": {"question": query},
                "result": _rag_tool_summary(
                    rag_result,
                    question=query,
                    status=retrieval_status,
                ),
            }
        )
        if not rag_result.chunks:
            warnings.append("No relevant plan context was retrieved; do not guess.")
    except RagError:
        warnings.append("Detailed plan requirements are temporarily unavailable; do not guess.")
        tool_results.append(
            {
                "tool": "search_plan_knowledge",
                "args": {"question": query},
                "result": _rag_tool_summary(
                    None,
                    question=query,
                    status="unavailable",
                    message="Plan knowledge was unavailable.",
                ),
            }
        )
        log.exception("Direct RAG retrieval failed")
    except Exception:
        warnings.append("Detailed plan requirements are temporarily unavailable; do not guess.")
        tool_results.append(
            {
                "tool": "search_plan_knowledge",
                "args": {"question": query},
                "result": _rag_tool_summary(
                    None,
                    question=query,
                    status="unavailable",
                    message="Plan knowledge was unavailable.",
                ),
            }
        )
        log.exception("Direct RAG retrieval failed unexpectedly")

    total_rag_ms = round((time.perf_counter() - rag_started) * 1000.0, 2)
    if rag_result is None or not rag_result.chunks:
        log_analytics_event(
            event_type="rag_retrieval",
            data={
                "session_id": session_id,
                "rag_used": True,
                "plan_id": resolved_plan.get("plan_id"),
                "document_ids": [],
                "chunk_ids": [],
                "sections": [],
                "embedding_ms": (
                    rag_result.timings_ms.get("embedding_ms", 0.0)
                    if rag_result
                    else 0.0
                ),
                "embedding_cache_hit": bool(
                    rag_result and rag_result.timings_ms.get("embedding_cache_hit", 0.0)
                ),
                "retrieval_ms": (
                    rag_result.timings_ms.get("search_ms", 0.0)
                    if rag_result
                    else 0.0
                ),
                "total_rag_ms": total_rag_ms,
                "result_count": 0,
                "confidence": 0.0,
                "route_reason": rag_route.reason,
                "status": retrieval_status,
            },
        )
        if rag_route.mode == "rag":
            return (
                "I could not retrieve the relevant plan details right now, so I do not want to guess. Please try again or ask for a representative.",
                tool_results,
                {
                    "llm_ms": 0.0,
                    "tool_ms": 0.0,
                    "rag_ms": total_rag_ms,
                },
                rag_result,
            )

    evidence = build_evidence(
        route=rag_route,
        structured_facts=structured_facts,
        resolved_plan=resolved_plan,
        rag_result=rag_result,
        warnings=warnings,
    )
    try:
        reply_text, generation_timing = generate_evidence_response(
            text,
            evidence.prompt_for(text),
        )
    except Exception:
        log.exception("Direct evidence generation failed")
        reply_text = (
            "I could not complete that plan explanation right now. "
            "Please try again or ask for a representative."
        )
        generation_timing = {"llm_ms": 0.0, "tool_ms": 0.0}

    log_analytics_event(
        event_type="rag_retrieval",
        data={
            "session_id": session_id,
            "rag_used": True,
            "plan_id": resolved_plan.get("plan_id"),
            "document_ids": (
                sorted({chunk.document_id for chunk in rag_result.chunks})
                if rag_result
                else []
            ),
            "chunk_ids": (
                [chunk.chunk_id for chunk in rag_result.chunks]
                if rag_result
                else []
            ),
            "sections": rag_result.sections if rag_result else [],
            "embedding_ms": (
                rag_result.timings_ms.get("embedding_ms", 0.0)
                if rag_result
                else 0.0
            ),
            "embedding_cache_hit": bool(
                rag_result and rag_result.timings_ms.get("embedding_cache_hit", 0.0)
            ),
            "retrieval_ms": (
                rag_result.timings_ms.get("search_ms", 0.0)
                if rag_result
                else 0.0
            ),
            "total_rag_ms": total_rag_ms,
            "result_count": len(rag_result.chunks) if rag_result else 0,
            "confidence": rag_result.confidence if rag_result else 0.0,
            "route_reason": rag_route.reason,
            "status": retrieval_status,
        },
    )
    return (
        reply_text,
        tool_results,
        {
            **generation_timing,
            "rag_ms": total_rag_ms,
            "embedding_ms": (
                rag_result.timings_ms.get("embedding_ms", 0.0)
                if rag_result
                else 0.0
            ),
            "retrieval_ms": (
                rag_result.timings_ms.get("search_ms", 0.0)
                if rag_result
                else 0.0
            ),
        },
        rag_result,
    )


def _run_agent_turn(
    text: str,
    session_id: str,
    procedure_code: str | None = None,
) -> tuple[str, list[dict], dict]:
    """
    Stream one turn through the LangGraph agent for the given session_id.
    Returns (reply_text, tool_results, timing_ms) where timing_ms contains:
      llm_ms: pure LLM time (first to last AI message)
      tool_ms: cumulative tool execution time
    """
    member_id = _session_member_id.get(session_id)
    config = get_config(
        session_id,
        member_id=member_id,
        procedure_code=procedure_code,
    )
    # P1.1: Select graph based on auth state — pre-auth gets 1 tool, post-auth gets the full tool set
    active_graph = get_graph(is_authenticated=member_id is not None)
    reply_text: str = ""
    tool_results: list[dict] = []
    pending_calls: dict[str, dict] = {}

    # Latency checkpoints
    model_started = time.perf_counter()
    log_latency_event(
        "model_request_start",
        session_id=session_id,
        path="langgraph_agent",
    )
    first_model_token_at: float | None = None
    t_llm_start: float | None = None
    t_llm_end:   float | None = None
    t_tool_total: float = 0.0

    try:
        for update in active_graph.stream(
            {"messages": [HumanMessage(content=text)]},
            config=config,
            stream_mode="updates",
        ):
            for node_name, node_output in update.items():
                msgs = node_output.get("messages", [])

                if node_name == "tools":
                    t_tool_node_start = time.perf_counter()
                    for msg in msgs:
                        if isinstance(msg, ToolMessage):
                            try:
                                result_data = json.loads(msg.content)
                            except (json.JSONDecodeError, TypeError):
                                result_data = msg.content

                            if msg.name == "find_innetwork_providers":
                                _remember_provider_options(session_id, result_data)

                            call_meta = pending_calls.pop(msg.tool_call_id, {})
                            tool_results.append({
                                "tool":   msg.name,
                                "args":   call_meta.get("args", {}),
                                "result": result_data,
                            })

                            # If authentication succeeded, record member_id for subsequent turns
                            if msg.name == "authenticate_member" and isinstance(result_data, dict):
                                if result_data.get("authenticated") and result_data.get("member_id"):
                                    try:
                                        _session_member_id[session_id] = int(result_data["member_id"])
                                    except (ValueError, TypeError):
                                        pass

                            # Stage the first live slot when the member has
                            # explicitly asked for the earliest/first one.
                            # This covers agents that ask for confirmation
                            # immediately after slot lookup without calling
                            # book_appointment until the next turn.
                            if (
                                msg.name == "get_available_slots"
                                and is_first_slot_selection_request(text)
                                and isinstance(result_data, list)
                                and result_data
                                and _session_member_id.get(session_id) is not None
                            ):
                                first_slot = result_data[0]
                                try:
                                    register_pending_booking(
                                        session_id=session_id,
                                        member_id=_session_member_id[session_id],
                                        provider_id=int(call_meta.get("args", {}).get("provider_id")),
                                        slot_id=int(first_slot["slot_id"]),
                                        procedure_code="CPT-99213",
                                        slot_datetime=first_slot.get("datetime"),
                                    )
                                except (KeyError, TypeError, ValueError):
                                    # Leave malformed/unavailable tool output
                                    # to the normal conversational error path.
                                    pass

                            log.info("Tool %s returned %d chars",
                                     msg.name, len(str(result_data)))
                    t_tool_total += (time.perf_counter() - t_tool_node_start) * 1000.0

                elif node_name == "agent":
                    for msg in msgs:
                        if isinstance(msg, AIMessage):
                            if first_model_token_at is None and (
                                msg.content or getattr(msg, "tool_calls", [])
                            ):
                                first_model_token_at = time.perf_counter()
                                log_latency_event(
                                    "first_model_token",
                                    session_id=session_id,
                                    ttft_ms=(first_model_token_at - model_started) * 1000.0,
                                    path="langgraph_agent",
                                    output_type=(
                                        "tool_call"
                                        if getattr(msg, "tool_calls", [])
                                        else "text"
                                    ),
                                )
                            if t_llm_start is None:
                                t_llm_start = time.perf_counter()
                            t_llm_end = time.perf_counter()
                            for tc in getattr(msg, "tool_calls", []):
                                pending_calls[tc["id"]] = {
                                    "tool": tc["name"],
                                    "args": tc.get("args", {}),
                                }
                            if not getattr(msg, "tool_calls", []) and msg.content:
                                if isinstance(msg.content, list):
                                    reply_text = "".join(
                                        b.get("text", "") if isinstance(b, dict) else str(b)
                                        for b in msg.content
                                    )
                                else:
                                    reply_text = str(msg.content)

    except Exception as exc:
        log_latency_event(
            "model_complete",
            session_id=session_id,
            duration_ms=(time.perf_counter() - model_started) * 1000.0,
            status="error",
            path="langgraph_agent",
        )
        err_str = str(exc)
        if "429" in err_str or "rate_limit" in err_str.lower():
            raise HTTPException(
                status_code=503,
                detail=(
                    "The AI service is temporarily rate-limited. "
                    "Please wait a minute and try again."
                ),
            )
        if "400" in err_str and "tool" in err_str.lower():
            raise HTTPException(
                status_code=500,
                detail=f"Agent tool error: {err_str[:300]}",
            )
        raise

    # Clean any stray markdown formatting, asterisks, and non-standard unicode punctuation for TTS compatibility
    import re
    if reply_text:
        reply_text = (
            reply_text.replace("\u2011", "-")
            .replace("\u2013", "-")
            .replace("\u2014", "-")
            .replace("\u2018", "'")
            .replace("\u2019", "'")
            .replace("\u201c", '"')
            .replace("\u201d", '"')
            .replace("*", "")
            .replace("`", "")
            .replace("_", "")
        )
        reply_text = re.sub(r"^#+\s*", "", reply_text, flags=re.MULTILINE)
        reply_text = re.sub(r" +", " ", reply_text).strip()

    llm_ms = (
        round((t_llm_end - t_llm_start) * 1000.0, 2)
        if t_llm_start and t_llm_end
        else 0.0
    )
    model_ms = round((time.perf_counter() - model_started) * 1000.0, 2)
    log_latency_event(
        "model_complete",
        session_id=session_id,
        duration_ms=model_ms,
        status="success",
        path="langgraph_agent",
    )
    timing = {
        "llm_ms": llm_ms,
        "ttft_ms": round(
            (first_model_token_at - model_started) * 1000.0
            if first_model_token_at is not None
            else model_ms,
            2,
        ),
        "tool_ms": round(t_tool_total, 2),
    }
    return reply_text, tool_results, timing


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health")
def health():
    """Wake-up ping for Render free tier -- returns immediately."""
    return {"status": "ok"}


@app.post("/agent/debug/rag")
def rag_debug(body: RagDebugRequest):
    """Return plan-scoped retrieval diagnostics in development only.

    This endpoint intentionally uses the server-side API-session map and does
    not accept a plan or member identifier from the caller. It remains a
    diagnostic surface; the live agent uses the same retrieval service through
    its deterministic direct evidence path.
    """
    if not _rag_debug_enabled():
        raise HTTPException(status_code=404, detail="Not found")
    if not body.query.strip():
        raise HTTPException(status_code=422, detail="query must not be empty")

    try:
        result = retrieve_plan_context(
            session_id=body.session_id,
            query=body.query,
            supabase_client=_supabase,
            session_pk_resolver=lambda session_id: _db_session_pk.get(session_id),
        )
    except RagAuthError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc
    except RagDisabledError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PlanIsolationError as exc:
        log.error("RAG plan-isolation check failed: %s", exc)
        raise HTTPException(
            status_code=500,
            detail="RAG plan isolation check failed.",
        ) from exc
    except RagError as exc:
        log.error("RAG debug retrieval failed: %s", exc)
        raise HTTPException(
            status_code=503,
            detail="RAG retrieval is temporarily unavailable.",
        ) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return result.as_dict()


_CLIENT_LATENCY_METRICS = frozenset(
    {
        "request_to_first_text_ms",
        "eos_to_first_text_ms",
        "request_to_first_audio_ms",
        "eos_to_first_audio_ms",
    }
)


@app.post("/agent/analytics/latency")
def client_latency(body: ClientLatencyRequest):
    """Accept browser-side voice timing without storing speech or PII."""
    if body.metric not in _CLIENT_LATENCY_METRICS:
        raise HTTPException(status_code=422, detail="Unsupported latency metric")
    log_latency_event(
        "client_latency",
        session_id=body.session_id,
        turn_id=body.turn_id,
        metric=body.metric,
        duration_ms=body.duration_ms,
        input_mode=body.input_mode,
        source="browser",
    )
    return {"accepted": True}


@app.get("/agent/analytics")
def agent_analytics():
    """
    Retrieve performance analytics, call counts, average latencies, and tool breakdowns.
    """
    def percentile(values: list[float], fraction: float) -> float | None:
        if not values:
            return None
        ordered = sorted(values)
        position = (len(ordered) - 1) * fraction
        lower = int(position)
        upper = min(lower + 1, len(ordered) - 1)
        weight = position - lower
        value = ordered[lower] + (ordered[upper] - ordered[lower]) * weight
        return round(value, 2)

    def latency_distribution(values: list[float]) -> dict[str, Any]:
        return {
            "count": len(values),
            "p50_ms": percentile(values, 0.50),
            "p95_ms": percentile(values, 0.95),
        }

    empty_latency = {
        "rag_used_rate": 0.0,
        "embedding_cache_hit_rate": 0.0,
        "low_confidence_count": 0,
        "rag_failure_count": 0,
        "rag_total": latency_distribution([]),
        "embedding": latency_distribution([]),
        "retrieval": latency_distribution([]),
        "eos_to_first_text": latency_distribution([]),
        "eos_to_first_audio": latency_distribution([]),
    }
    if not os.path.exists(ANALYTICS_LOG_PATH):
        return {
            "total_turns": 0,
            "total_tool_executions": 0,
            "avg_turn_duration_ms": 0.0,
            "tools_breakdown": {},
            "latency": empty_latency,
            "recent_events": [],
        }

    turns = []
    tools = []
    rag_total_values: list[float] = []
    embedding_values: list[float] = []
    retrieval_values: list[float] = []
    cache_observations: list[bool] = []
    eos_to_first_text_values: list[float] = []
    eos_to_first_audio_values: list[float] = []
    low_confidence_count = 0
    rag_failure_count = 0
    
    try:
        with open(ANALYTICS_LOG_PATH, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                    event_type = record.get("event_type")
                    if event_type == "agent_turn":
                        turns.append(record)
                    elif event_type == "tool_execution":
                        tools.append(record)
                    elif event_type == "rag_retrieval":
                        for target, key in (
                            (rag_total_values, "total_rag_ms"),
                            (embedding_values, "embedding_ms"),
                            (retrieval_values, "retrieval_ms"),
                        ):
                            try:
                                value = float(record.get(key))
                            except (TypeError, ValueError):
                                continue
                            if value >= 0:
                                target.append(value)
                        try:
                            if float(record.get("confidence", 0.0)) < 0.5:
                                low_confidence_count += 1
                        except (TypeError, ValueError):
                            low_confidence_count += 1
                        if record.get("status") in {"unavailable", "error"}:
                            rag_failure_count += 1
                    elif event_type == "embedding_end":
                        if "cache_hit" in record:
                            cache_observations.append(bool(record.get("cache_hit")))
                    elif event_type == "client_latency":
                        metric = record.get("metric")
                        try:
                            duration = float(record.get("duration_ms"))
                        except (TypeError, ValueError):
                            continue
                        if duration < 0:
                            continue
                        if metric == "eos_to_first_text_ms":
                            eos_to_first_text_values.append(duration)
                        elif metric == "eos_to_first_audio_ms":
                            eos_to_first_audio_values.append(duration)
                except json.JSONDecodeError:
                    continue
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to read analytics log: {exc}")

    avg_turn_ms = (
        sum(t.get("total_duration_ms", 0.0) for t in turns) / len(turns)
        if turns else 0.0
    )

    tool_stats: dict[str, dict[str, Any]] = {}
    for t in tools:
        t_name = t.get("tool_name", "unknown")
        dur = t.get("duration_ms", 0.0)
        if t_name not in tool_stats:
            tool_stats[t_name] = {"count": 0, "total_duration_ms": 0.0, "avg_duration_ms": 0.0}
        tool_stats[t_name]["count"] += 1
        tool_stats[t_name]["total_duration_ms"] += dur
        tool_stats[t_name]["avg_duration_ms"] = round(
            tool_stats[t_name]["total_duration_ms"] / tool_stats[t_name]["count"], 2
        )

    rag_turn_count = sum(1 for turn in turns if turn.get("rag_used") is True)
    latency_summary = {
        "rag_used_rate": round(rag_turn_count / len(turns), 4) if turns else 0.0,
        "embedding_cache_hit_rate": round(
            sum(cache_observations) / len(cache_observations), 4
        )
        if cache_observations
        else 0.0,
        "low_confidence_count": low_confidence_count,
        "rag_failure_count": rag_failure_count,
        "rag_total": latency_distribution(rag_total_values),
        "embedding": latency_distribution(embedding_values),
        "retrieval": latency_distribution(retrieval_values),
        "eos_to_first_text": latency_distribution(eos_to_first_text_values),
        "eos_to_first_audio": latency_distribution(eos_to_first_audio_values),
    }

    return {
        "total_turns": len(turns),
        "total_tool_executions": len(tools),
        "avg_turn_duration_ms": round(avg_turn_ms, 2),
        "tools_breakdown": tool_stats,
        "latency": latency_summary,
        "recent_turns": turns[-10:],
    }


@app.post("/agent/message", response_model=MessageResponse)
def agent_message(body: MessageRequest, background_tasks: BackgroundTasks):
    """
    Send one user message through the LangGraph agent (conversational auth).

    - Looks up or creates an unauthenticated conversation_sessions row for session_id.
    - Runs the message through the agent (reuses graph + MemorySaver per session_id).
    - Appends user + assistant messages to transcript_json in Supabase asynchronously.
    - Returns spoken reply_text and structured_data (member_card or tool card).
    """
    if not body.text.strip():
        raise HTTPException(status_code=422, detail="text must not be empty")

    request_started = time.perf_counter()
    emergency = detect_emergency(body.text)
    t_sess_token  = active_session_id.set(body.session_id)
    t_tools_token = current_turn_tools.set([])
    turn_id       = new_turn_id()
    t_tid_token   = current_turn_id.set(turn_id)
    rag_used = False
    sources: list[dict[str, Any]] = []
    log_latency_event(
        "request_received",
        session_id=body.session_id,
        input_mode=body.client_input_mode,
        client_eos_present=body.client_eos_at_ms is not None,
        path="message",
    )

    try:
        # P0 safety guard: this branch runs before session lookup, auth, graph,
        # coverage, provider, or appointment processing.
        if emergency["is_emergency"]:
            emergency_duration_ms = round(
                (time.perf_counter() - request_started) * 1000.0,
                2,
            )
            log_latency_event(
                "response_complete",
                session_id=body.session_id,
                duration_ms=emergency_duration_ms,
                status="success",
                path="message",
                response_kind="emergency",
            )
            log_analytics_event(
                event_type="emergency_detected",
                data={
                    "session_id": body.session_id,
                    "severity": emergency["severity"],
                },
            )
            return MessageResponse(
                reply_text=EMERGENCY_REPLY,
                structured_data={
                    "type": "emergency",
                    "data": {"action": "call_911"},
                },
                turn_id=turn_id,
                intent="emergency",
                session_state={
                    "current_step": "emergency",
                    "authenticated": False,
                    "current_intent": "emergency",
                    "pending_booking": False,
                    "pending_booking_confirmed": False,
                },
                safety_flags=["emergency_detected"],
                timing={"total_duration_ms": emergency_duration_ms},
            )

        t_start = request_started

        # 1. Ensure DB session row exists
        t0_db = time.perf_counter()
        db_pk = _get_or_create_db_session(body.session_id)
        db_session_ms = (time.perf_counter() - t0_db) * 1000.0

        state = _ensure_session_state(body.session_id, db_pk)
        pending = get_pending_booking(body.session_id)
        routing_state = state.model_copy(
            update={
                "pending_booking": bool(pending),
                "pending_booking_confirmed": bool(
                    pending and pending.pending_booking_confirmed
                ),
            }
        )
        auth_stage = routing_state.auth_stage or _auth_stage_for(body.session_id)
        routing_started = time.perf_counter()
        log_latency_event(
            "routing_start",
            session_id=body.session_id,
            path="message",
        )
        decision = route_intent(body.text, routing_state)
        rag_route = classify_rag_need(
            body.text,
            routing_state,
            current_intent=decision.intent,
        )
        routing_ms = round((time.perf_counter() - routing_started) * 1000.0, 2)
        log_latency_event(
            "routing_end",
            session_id=body.session_id,
            duration_ms=routing_ms,
            status="success",
            path="message",
            intent=decision.intent,
            rag_mode=rag_route.mode,
        )
        response_intent: str | None = decision.intent
        log_analytics_event(
            event_type="intent_classified",
            data={"session_id": body.session_id, "intent": decision.intent},
        )
        log_analytics_event(
            event_type="rag_route",
            data={
                "session_id": body.session_id,
                "use_rag": rag_route.use_rag,
                "mode": rag_route.mode,
                "reason": rag_route.reason,
            },
        )

        pre_turn_results: list[dict] = []
        procedure_code: str | None = None
        direct_clarification = False
        direct_handoff = decision.intent == "live_agent"
        direct_provider_selection: dict[str, Any] | None = None
        direct_provider_clarification = False
        provider_options_for_response: list[dict[str, Any]] = []
        if direct_handoff:
            pre_turn_results.append({
                "tool": "live_agent",
                "args": {},
                "result": {"type": "live_agent", "status": "mock_handoff"},
            })
        if (
            routing_state.authenticated
            and decision.intent in {"coverage_check", "cost_estimate"}
            and not (rag_route.use_rag and rag_route.mode == "rag")
        ):
            procedure_resolution = _resolve_requested_procedure(body.text, routing_state)
            pre_turn_results.append({
                "tool": "resolve_procedure_alias",
                "args": {"user_text": body.text},
                "result": procedure_resolution,
            })
            if procedure_resolution.get("matched"):
                procedure_code = procedure_resolution.get("procedure_code")
                log_analytics_event(
                    event_type="procedure_resolved",
                    data={
                        "session_id": body.session_id,
                        "procedure_code": procedure_code,
                        "matched_alias": procedure_resolution.get("matched_alias"),
                    },
                )
            else:
                direct_clarification = True
                log_analytics_event(
                    event_type="procedure_alias_ambiguous" if procedure_resolution.get("ambiguous") else "clarification_requested",
                    data={"session_id": body.session_id, "reason": procedure_resolution.get("reason")},
                )

        if (
            routing_state.authenticated
            and not direct_handoff
            and not routing_state.pending_procedure_clarification
            and routing_state.current_step == "choose_provider"
            and routing_state.provider_options
        ):
            direct_provider_selection = resolve_provider_choice(
                body.text, routing_state.provider_options
            )
            if direct_provider_selection is None and (
                decision.intent in {"booking_request", "slot_search", "provider_search"}
                or mentions_provider_choice(body.text)
            ):
                direct_provider_clarification = True
                provider_options_for_response = [
                    dict(provider) for provider in routing_state.provider_options
                ]

        # P0 transaction guard: explicit confirmation is handled without an
        # LLM interpretation and calls the existing DB tool exactly once.
        if direct_provider_selection is not None:
            provider, slots, _updated = _select_provider_and_slots(
                body.session_id,
                db_pk,
                routing_state,
                int(direct_provider_selection["provider_id"]),
            )
            reply_text = f"I selected {provider['name']}. Choose an available appointment time."
            tool_results = [{
                "tool": "get_available_slots",
                "args": {
                    "provider_id": provider["provider_id"],
                    "provider_name": provider["name"],
                },
                "result": slots,
            }]
            decision = IntentDecision(
                "slot_search", 1.0, reason="explicit provider choice"
            )
            response_intent = "slot_search"
            turn_timing = {"llm_ms": 0.0, "tool_ms": 0.0}
            agent_turn_ms = 0.0
        elif direct_provider_clarification:
            reply_text = _provider_selection_prompt(provider_options_for_response)
            tool_results = [{
                "tool": "find_innetwork_providers",
                "args": {
                    "specialty": routing_state.specialty,
                    "city": routing_state.city,
                },
                "result": provider_options_for_response,
            }]
            decision = IntentDecision(
                "provider_search", 1.0, reason="provider choice required"
            )
            response_intent = "provider_search"
            turn_timing = {"llm_ms": 0.0, "tool_ms": 0.0}
            agent_turn_ms = 0.0
        elif direct_clarification:
            if procedure_resolution.get("ambiguous"):
                reply_text = (
                    "I can check that. Which part of the body is the MRI for?"
                    if "MRI" in str(procedure_resolution.get("reason", "")).upper()
                    else "I can check that. Which specific procedure would you like me to look up?"
                )
            else:
                reply_text = "Which specific procedure would you like me to check?"
            tool_results = pre_turn_results
            turn_timing = {"llm_ms": 0.0, "tool_ms": 0.0}
            agent_turn_ms = 0.0
        elif rag_route.use_rag:
            t0_agent = time.perf_counter()
            direct_reply, rag_tool_results, turn_timing, rag_result = _run_direct_rag_turn(
                body.text,
                body.session_id,
                rag_route,
                procedure_code=procedure_code,
            )
            reply_text = direct_reply
            tool_results = pre_turn_results + rag_tool_results
            agent_turn_ms = (time.perf_counter() - t0_agent) * 1000.0
            rag_used = True
            sources = _rag_sources(rag_result)
        elif direct_handoff:
            reply_text = (
                "I can connect you with a representative. This prototype does not "
                "transfer calls yet, but your conversation context is ready for handoff."
            )
            tool_results = pre_turn_results
            turn_timing = {"llm_ms": 0.0, "tool_ms": 0.0}
            agent_turn_ms = 0.0
        elif pending and (
            body.confirmed or is_explicit_booking_confirmation(body.text)
        ):
            try:
                confirm_pending_booking(body.session_id)
                t0_agent = time.perf_counter()
                booking_result = execute_confirmed_booking(
                    body.session_id, _book_appointment
                )
                agent_turn_ms = (time.perf_counter() - t0_agent) * 1000.0
            except (BookingConfirmationRequired, BookingStateError) as exc:
                raise HTTPException(
                    status_code=409,
                    detail={
                        "code": "BOOKING_CONFIRMATION_REQUIRED",
                        "message": str(exc),
                    },
                ) from exc

            details = booking_result.get("confirmation_details") or {}
            confirmation_time = format_datetime_for_user(details.get("datetime")) or "the selected time"
            reply_text = (
                f"Your appointment is confirmed with {details.get('provider_name', 'the selected provider')} "
                f"for {confirmation_time}. "
                f"Confirmation number {booking_result.get('appointment_id')}."
            )
            tool_results = [{
                "tool": "book_appointment",
                "args": {
                    "member_id": pending.member_id,
                    "provider_id": pending.provider_id,
                    "slot_id": pending.slot_id,
                    "procedure_code": pending.procedure_code,
                },
                "result": booking_result,
            }]
            turn_timing = {"llm_ms": 0.0, "tool_ms": 0.0}
            response_intent = "booking_confirmation"
        else:
            # 2. Run the agent turn. The wrapped booking tool can only return a
            # confirmation-required result until this branch is reached.
            t0_agent = time.perf_counter()
            reply_text, agent_tool_results, turn_timing = _run_agent_turn(
                body.text,
                body.session_id,
                procedure_code=procedure_code,
            )
            provider_options_from_turn = _provider_options_from_results(agent_tool_results)
            same_turn_provider = resolve_provider_choice(
                body.text, provider_options_from_turn
            )
            if same_turn_provider is not None:
                provider, slots, _updated = _select_provider_and_slots(
                    body.session_id,
                    db_pk,
                    routing_state,
                    int(same_turn_provider["provider_id"]),
                )
                reply_text = f"I selected {provider['name']}. Choose an available appointment time."
                agent_tool_results = [
                    item for item in agent_tool_results
                    if item.get("tool") == "find_innetwork_providers"
                ] + [{
                    "tool": "get_available_slots",
                    "args": {
                        "provider_id": provider["provider_id"],
                        "provider_name": provider["name"],
                    },
                    "result": slots,
                }]
                decision = IntentDecision(
                    "slot_search", 1.0, reason="explicit provider choice"
                )
                response_intent = "slot_search"
                provider_options_for_response = []
            else:
                provider_options_for_response = _provider_choice_required(
                    routing_state, agent_tool_results
                )
            if provider_options_for_response:
                # A model may try to continue from a provider list in the same
                # turn. The application owns this boundary and replaces that
                # response with an explicit choice prompt.
                reply_text = _provider_selection_prompt(provider_options_for_response)
                decision = IntentDecision(
                    "provider_search", 1.0, reason="provider choice required"
                )
                response_intent = "provider_search"
            tool_results = pre_turn_results + agent_tool_results
            agent_turn_ms = (time.perf_counter() - t0_agent) * 1000.0

        reply_text = normalize_datetime_text(reply_text or "")
        first_text_ms = round(
            (time.perf_counter() - request_started) * 1000.0,
            2,
        )
        log_latency_event(
            "first_text",
            session_id=body.session_id,
            duration_ms=first_text_ms,
            status="success",
            path="message",
        )

        _update_auth_stage(
            body.session_id, body.text, tool_results, current_stage=auth_stage
        )
        state = _sync_state_after_turn(
            db_pk,
            routing_state,
            decision,
            body.text,
            tool_results,
        )

        # 3. Synthesize speech via Google Cloud TTS (best-effort; falls back to browser TTS on failure)
        import base64 as _b64
        audio_content: str | None = None
        tts_ms = 0.0
        effective_reply = reply_text or "(no reply generated)"
        if effective_reply.strip():
            t0_tts = time.perf_counter()
            log_latency_event(
                "tts_request_start",
                session_id=body.session_id,
                path="message",
            )
            tts_bytes = synthesize_speech(effective_reply)
            tts_ms = (time.perf_counter() - t0_tts) * 1000.0
            log_latency_event(
                "tts_request_end",
                session_id=body.session_id,
                duration_ms=tts_ms,
                status="success" if tts_bytes else "fallback_browser",
                path="message",
            )
            if tts_bytes:
                audio_content = _b64.b64encode(tts_bytes).decode("utf-8")
                log.info("Cloud TTS synthesized %d bytes in %.1fms", len(tts_bytes), tts_ms)
            else:
                log.info("Cloud TTS unavailable (%.1fms) — frontend will use browser TTS", tts_ms)

        # 4. Pick best structured_data for frontend card rendering
        structured_data = (
            {"type": "find_innetwork_providers", "data": provider_options_for_response}
            if provider_options_for_response
            else _pick_structured_data(tool_results)
        )

        total_duration_ms = (time.perf_counter() - t_start) * 1000.0
        response_timing: dict[str, float] = {
            "db_session_ms": round(db_session_ms, 2),
            "routing_ms": routing_ms,
            "agent_turn_ms": round(agent_turn_ms, 2),
            "llm_ms": round(float(turn_timing.get("llm_ms", 0.0)), 2),
            "ttft_ms": round(float(turn_timing.get("ttft_ms", 0.0)), 2),
            "tool_ms": round(float(turn_timing.get("tool_ms", 0.0)), 2),
            "first_text_ms": first_text_ms,
            "tts_ms": round(tts_ms, 2),
            "total_duration_ms": round(total_duration_ms, 2),
        }
        for timing_key in ("rag_ms", "embedding_ms", "retrieval_ms"):
            if timing_key in turn_timing:
                response_timing[timing_key] = round(
                    float(turn_timing[timing_key]), 2
                )

        log.info(
            "Turn %s completed in %.2fms | db=%.1fms llm=%.1fms tools=%.1fms | tools=%d | session=%s",
            turn_id, total_duration_ms, db_session_ms,
            turn_timing["llm_ms"], turn_timing["tool_ms"],
            len(tool_results), body.session_id,
        )

        tools_called_summary = [{"tool": t["tool"], "args": t["args"]} for t in tool_results]
        captured_tools = list(current_turn_tools.get() or [])

        # 4. Offload transcript persistence to async background task (non-blocking)
        background_tasks.add_task(
            _append_to_transcript,
            db_pk,
            body.text,
            reply_text,
            tools_called_summary,
            auth_stage,
        )

        # Log turn level performance metrics to analytics.jsonl
        log_analytics_event(
            event_type="agent_turn",
            data={
                "session_id": body.session_id,
                "db_pk": db_pk,
                "intent": response_intent,
                "conversation_step": state.current_step,
                "user_text_len": len(body.text),
                "reply_text_len": len(reply_text),
                "tools_called": [t["tool"] for t in tool_results],
                "tool_count": len(tool_results),
                "db_session_ms": round(db_session_ms, 2),
                "agent_turn_ms": round(agent_turn_ms, 2),
                "routing_ms": routing_ms,
                "llm_ms":        turn_timing["llm_ms"],
                "ttft_ms":       turn_timing.get("ttft_ms", 0.0),
                "tool_ms":       turn_timing["tool_ms"],
                "first_text_ms": first_text_ms,
                "tts_ms":         round(tts_ms, 2),
                "total_duration_ms": round(total_duration_ms, 2),
                "rag_used": rag_used,
                "input_mode": body.client_input_mode,
                "frontend_fetch_latency_ms": (
                    round(time.time() * 1000 - body.client_started_at_ms, 2)
                    if body.client_started_at_ms else None
                ),
            },
        )

        # Write pretty per-session log file asynchronously
        background_tasks.add_task(
            write_session_turn_log,
            session_id=body.session_id,
            user_prompt=body.text,
            reply_text=reply_text,
            db_session_ms=db_session_ms,
            agent_turn_ms=agent_turn_ms,
            transcript_ms=0.0,
            total_duration_ms=total_duration_ms,
            tools_called=captured_tools,
            auth_stage=auth_stage,
        )

        # Build response — only include audio_content if Cloud TTS succeeded
        response_kwargs: dict = {
            "reply_text": effective_reply,
            "structured_data": structured_data,
            "turn_id": turn_id,
            "intent": response_intent,
            "session_state": _public_session_state(state),
            "ui_actions": _ui_actions_for(state),
            "rag_used": rag_used,
            "sources": sources,
            "timing": response_timing,
        }
        if audio_content is not None:
            response_kwargs["audio_content"] = audio_content

        log_latency_event(
            "response_complete",
            session_id=body.session_id,
            duration_ms=total_duration_ms,
            status="success",
            path="message",
            response_kind="message",
            rag_used=rag_used,
            first_text_ms=first_text_ms,
            tts_ms=round(tts_ms, 2),
        )

        return MessageResponse(**response_kwargs)
    finally:
        active_session_id.reset(t_sess_token)
        current_turn_tools.reset(t_tools_token)
        current_turn_id.reset(t_tid_token)


@app.post("/agent/stream")
def agent_stream(body: MessageRequest):
    """
    Stream agent response tokens real-time over Server-Sent Events (SSE).
    Enables instant Text-To-Speech (TTS) audio playback on the frontend.
    """
    if not body.text.strip():
        raise HTTPException(status_code=422, detail="text must not be empty")

    request_started = time.perf_counter()
    emergency = detect_emergency(body.text)

    # Prepare the response under the request context. A sync generator may be
    # resumed on another worker context by Starlette, so ContextVar tokens must
    # not span a yield point.
    t_sess_token = active_session_id.set(body.session_id)
    t_tools_token = current_turn_tools.set([])
    t_tid_token = current_turn_id.set(new_turn_id())
    stream_turn_id = current_turn_id.get()
    rag_used = False
    sources: list[dict[str, Any]] = []
    stream_turn_timing: dict[str, float] = {}
    routing_ms = 0.0
    first_text_ms = 0.0
    log_latency_event(
        "request_received",
        session_id=body.session_id,
        turn_id=stream_turn_id,
        input_mode=body.client_input_mode,
        client_eos_present=body.client_eos_at_ms is not None,
        path="stream",
    )
    try:
        if emergency["is_emergency"]:
            reply_text = EMERGENCY_REPLY
            structured_data = {
                "type": "emergency",
                "data": {"action": "call_911"},
            }
            metadata = {
                "intent": "emergency",
                "session_state": {
                    "current_step": "emergency",
                    "authenticated": False,
                    "current_intent": "emergency",
                    "pending_booking": False,
                    "pending_booking_confirmed": False,
                },
                "ui_actions": [],
                "safety_flags": ["emergency_detected"],
                "rag_used": False,
                "sources": [],
            }
            first_text_ms = round(
                (time.perf_counter() - request_started) * 1000.0,
                2,
            )
            log_latency_event(
                "first_text",
                session_id=body.session_id,
                turn_id=stream_turn_id,
                duration_ms=first_text_ms,
                status="success",
                path="stream",
            )
            metadata["timing"] = {
                "routing_ms": 0.0,
                "ttft_ms": 0.0,
                "first_text_ms": first_text_ms,
            }
        else:
            # Keep stream session setup consistent with /agent/message.
            db_pk = _get_or_create_db_session(body.session_id)
            state = _ensure_session_state(body.session_id, db_pk)
            pending = get_pending_booking(body.session_id)
            routing_state = state.model_copy(
                update={
                    "pending_booking": bool(pending),
                    "pending_booking_confirmed": bool(
                        pending and pending.pending_booking_confirmed
                    ),
                }
            )
            routing_started = time.perf_counter()
            log_latency_event(
                "routing_start",
                session_id=body.session_id,
                turn_id=stream_turn_id,
                path="stream",
            )
            decision = route_intent(body.text, routing_state)
            rag_route = classify_rag_need(
                body.text,
                routing_state,
                current_intent=decision.intent,
            )
            routing_ms = round(
                (time.perf_counter() - routing_started) * 1000.0,
                2,
            )
            log_latency_event(
                "routing_end",
                session_id=body.session_id,
                turn_id=stream_turn_id,
                duration_ms=routing_ms,
                status="success",
                path="stream",
                intent=decision.intent,
                rag_mode=rag_route.mode,
            )
            log_analytics_event(
                event_type="rag_route",
                data={
                    "session_id": body.session_id,
                    "use_rag": rag_route.use_rag,
                    "mode": rag_route.mode,
                    "reason": rag_route.reason,
                },
            )
            pre_turn_results: list[dict] = []
            procedure_code: str | None = None
            direct_clarification = False
            direct_handoff = decision.intent == "live_agent"
            direct_provider_selection: dict[str, Any] | None = None
            direct_provider_clarification = False
            provider_options_for_response: list[dict[str, Any]] = []
            if direct_handoff:
                pre_turn_results.append({
                    "tool": "live_agent",
                    "args": {},
                    "result": {"type": "live_agent", "status": "mock_handoff"},
                })
            if (
                routing_state.authenticated
                and decision.intent in {"coverage_check", "cost_estimate"}
                and not (rag_route.use_rag and rag_route.mode == "rag")
            ):
                procedure_resolution = _resolve_requested_procedure(body.text, routing_state)
                pre_turn_results.append({
                    "tool": "resolve_procedure_alias",
                    "args": {"user_text": body.text},
                    "result": procedure_resolution,
                })
                if procedure_resolution.get("matched"):
                    procedure_code = procedure_resolution.get("procedure_code")
                else:
                    direct_clarification = True

            if (
                routing_state.authenticated
                and not direct_handoff
                and not routing_state.pending_procedure_clarification
                and routing_state.current_step == "choose_provider"
                and routing_state.provider_options
            ):
                direct_provider_selection = resolve_provider_choice(
                    body.text, routing_state.provider_options
                )
                if direct_provider_selection is None and (
                    decision.intent in {"booking_request", "slot_search", "provider_search"}
                    or mentions_provider_choice(body.text)
                ):
                    direct_provider_clarification = True
                    provider_options_for_response = [
                        dict(provider) for provider in routing_state.provider_options
                    ]

            if direct_provider_selection is not None:
                provider, slots, _updated = _select_provider_and_slots(
                    body.session_id,
                    db_pk,
                    routing_state,
                    int(direct_provider_selection["provider_id"]),
                )
                reply_text = f"I selected {provider['name']}. Choose an available appointment time."
                tool_results = [{
                    "tool": "get_available_slots",
                    "args": {
                        "provider_id": provider["provider_id"],
                        "provider_name": provider["name"],
                    },
                    "result": slots,
                }]
                decision = IntentDecision(
                    "slot_search", 1.0, reason="explicit provider choice"
                )
            elif direct_provider_clarification:
                reply_text = _provider_selection_prompt(provider_options_for_response)
                tool_results = [{
                    "tool": "find_innetwork_providers",
                    "args": {
                        "specialty": routing_state.specialty,
                        "city": routing_state.city,
                    },
                    "result": provider_options_for_response,
                }]
                decision = IntentDecision(
                    "provider_search", 1.0, reason="provider choice required"
                )
            elif direct_clarification:
                if procedure_resolution.get("ambiguous"):
                    reply_text = (
                        "I can check that. Which part of the body is the MRI for?"
                        if "MRI" in str(procedure_resolution.get("reason", "")).upper()
                        else "I can check that. Which specific procedure would you like me to look up?"
                    )
                else:
                    reply_text = "Which specific procedure would you like me to check?"
                tool_results = pre_turn_results
                structured_data = _pick_structured_data(tool_results)
            elif rag_route.use_rag:
                direct_reply, rag_tool_results, stream_turn_timing, rag_result = _run_direct_rag_turn(
                    body.text,
                    body.session_id,
                    rag_route,
                    procedure_code=procedure_code,
                )
                reply_text = direct_reply
                tool_results = pre_turn_results + rag_tool_results
                rag_used = True
                sources = _rag_sources(rag_result)
            elif direct_handoff:
                reply_text = (
                    "I can connect you with a representative. This prototype does not "
                    "transfer calls yet, but your conversation context is ready for handoff."
                )
                tool_results = pre_turn_results
                structured_data = _pick_structured_data(tool_results)
            elif pending and (
                body.confirmed or is_explicit_booking_confirmation(body.text)
            ):
                try:
                    confirm_pending_booking(body.session_id)
                    booking_result = execute_confirmed_booking(
                        body.session_id, _book_appointment
                    )
                except (BookingConfirmationRequired, BookingStateError) as exc:
                    raise HTTPException(
                        status_code=409,
                        detail={
                            "code": "BOOKING_CONFIRMATION_REQUIRED",
                            "message": str(exc),
                        },
                    ) from exc

                details = booking_result.get("confirmation_details") or {}
                confirmation_time = format_datetime_for_user(details.get("datetime")) or "the selected time"
                reply_text = (
                    f"Your appointment is confirmed with {details.get('provider_name', 'the selected provider')} "
                    f"for {confirmation_time}. "
                    f"Confirmation number {booking_result.get('appointment_id')}."
                )
                tool_results = [{
                    "tool": "book_appointment",
                    "args": {
                        "member_id": pending.member_id,
                        "provider_id": pending.provider_id,
                        "slot_id": pending.slot_id,
                        "procedure_code": pending.procedure_code,
                    },
                    "result": booking_result,
                }]
            else:
                # _run_agent_turn returns (reply, tools, timing); the timing
                # value was previously omitted here and caused tuple-unpack
                # failures for every stream request.
                reply_text, agent_tool_results, stream_turn_timing = _run_agent_turn(
                    body.text,
                    body.session_id,
                    procedure_code=procedure_code,
                )
                provider_options_from_turn = _provider_options_from_results(agent_tool_results)
                same_turn_provider = resolve_provider_choice(
                    body.text, provider_options_from_turn
                )
                if same_turn_provider is not None:
                    provider, slots, _updated = _select_provider_and_slots(
                        body.session_id,
                        db_pk,
                        routing_state,
                        int(same_turn_provider["provider_id"]),
                    )
                    reply_text = f"I selected {provider['name']}. Choose an available appointment time."
                    agent_tool_results = [
                        item for item in agent_tool_results
                        if item.get("tool") == "find_innetwork_providers"
                    ] + [{
                        "tool": "get_available_slots",
                        "args": {
                            "provider_id": provider["provider_id"],
                            "provider_name": provider["name"],
                        },
                        "result": slots,
                    }]
                    decision = IntentDecision(
                        "slot_search", 1.0, reason="explicit provider choice"
                    )
                else:
                    provider_options_for_response = _provider_choice_required(
                        routing_state, agent_tool_results
                    )
                if provider_options_for_response:
                    reply_text = _provider_selection_prompt(provider_options_for_response)
                    decision = IntentDecision(
                        "provider_search", 1.0, reason="provider choice required"
                    )
                tool_results = pre_turn_results + agent_tool_results
            reply_text = normalize_datetime_text(reply_text or "")
            first_text_ms = round(
                (time.perf_counter() - request_started) * 1000.0,
                2,
            )
            log_latency_event(
                "first_text",
                session_id=body.session_id,
                turn_id=stream_turn_id,
                duration_ms=first_text_ms,
                status="success",
                path="stream",
            )
            structured_data = (
                {"type": "find_innetwork_providers", "data": provider_options_for_response}
                if provider_options_for_response
                else _pick_structured_data(tool_results)
            )
            _update_auth_stage(
                body.session_id,
                body.text,
                tool_results,
                current_stage=routing_state.auth_stage or "awaiting_ssn",
            )
            state = _sync_state_after_turn(
                db_pk,
                routing_state,
                decision,
                body.text,
                tool_results,
            )
            metadata = {
                "intent": decision.intent,
                "session_state": _public_session_state(state),
                "ui_actions": _ui_actions_for(state),
                "safety_flags": [],
                "rag_used": rag_used,
                "sources": sources,
                "timing": {
                    "routing_ms": routing_ms,
                    "ttft_ms": round(float(stream_turn_timing.get("ttft_ms", 0.0)), 2),
                    "first_text_ms": first_text_ms,
                    **{
                        key: round(float(stream_turn_timing[key]), 2)
                        for key in ("rag_ms", "embedding_ms", "retrieval_ms")
                        if key in stream_turn_timing
                    },
                },
            }
    finally:
        active_session_id.reset(t_sess_token)
        current_turn_tools.reset(t_tools_token)
        current_turn_id.reset(t_tid_token)

    events: list[str] = []
    if rag_used:
        events.append(
            f"data: {json.dumps({'type': 'status', 'status': 'checking_plan'})}\n\n"
        )
    for source in sources:
        events.append(
            f"data: {json.dumps({'type': 'source', 'source': source})}\n\n"
        )
    events.extend(
        [
            f"data: {json.dumps({'type': 'text_delta', 'text': reply_text})}\n\n",
            # Preserve the original event shape for existing stream clients.
            f"data: {json.dumps({'type': 'token', 'content': reply_text})}\n\n",
        ]
    )
    if structured_data:
        events.append(
            f"data: {json.dumps({'type': 'structured_data', 'data': structured_data})}\n\n"
        )
    events.append(f"data: {json.dumps({'type': 'metadata', **metadata})}\n\n")
    events.append(f"data: {json.dumps({'type': 'done', **metadata})}\n\n")
    events.append("data: [DONE]\n\n")

    def event_generator():
        stream_started = time.perf_counter()
        log_latency_event(
            "response_stream_start",
            session_id=body.session_id,
            turn_id=stream_turn_id,
            duration_ms=(stream_started - request_started) * 1000.0,
            status="success",
            path="stream",
        )
        completed = False
        try:
            yield from events
            completed = True
        finally:
            log_latency_event(
                "response_complete",
                session_id=body.session_id,
                turn_id=stream_turn_id,
                duration_ms=(time.perf_counter() - request_started) * 1000.0,
                status="success" if completed else "aborted",
                path="stream",
                rag_used=rag_used,
                first_text_ms=first_text_ms,
            )

    return StreamingResponse(event_generator(), media_type="text/event-stream")


# ---------------------------------------------------------------------------
# Deterministic booking UX actions
# ---------------------------------------------------------------------------

def _require_action_state(session_id: str) -> tuple[int, AgentSessionState]:
    if not session_id.strip():
        raise HTTPException(
            status_code=422,
            detail={"code": "VALIDATION_ERROR", "message": "session_id must not be empty"},
        )
    db_pk = _get_or_create_db_session(session_id)
    state = _ensure_session_state(session_id, db_pk)
    if not state.authenticated or state.member_id is None:
        raise HTTPException(
            status_code=401,
            detail={
                "code": "AUTH_REQUIRED",
                "message": "Please verify your membership before continuing.",
            },
        )
    return db_pk, state


def _persist_action_state(db_pk: int, state: AgentSessionState) -> AgentSessionState:
    saved = save_session_state(state)
    _persist_session_state(db_pk, saved)
    return saved


def _select_provider_and_slots(
    session_id: str,
    db_pk: int,
    state: AgentSessionState,
    provider_id: int,
) -> tuple[dict[str, Any], list[dict[str, Any]], AgentSessionState]:
    """Apply an explicit provider selection and load its current slots."""
    offered_provider_ids = {
        int(option["provider_id"])
        for option in state.provider_options
        if option.get("provider_id") is not None
    }
    if offered_provider_ids and int(provider_id) not in offered_provider_ids:
        raise HTTPException(
            status_code=409,
            detail={
                "code": "PROVIDER_NOT_FOUND",
                "message": "Please choose one of the providers shown in the list.",
            },
        )
    try:
        provider = _get_provider(provider_id)
    except Exception as exc:
        raise HTTPException(
            status_code=404,
            detail={"code": "PROVIDER_NOT_FOUND", "message": "That provider is no longer available."},
        ) from exc

    if not provider.get("in_network", False):
        raise HTTPException(
            status_code=409,
            detail={
                "code": "PROVIDER_NOT_FOUND",
                "message": "Please choose an in-network provider for this booking flow.",
            },
        )

    try:
        slots = _get_available_slots(provider_id)
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail={"code": "DATABASE_ERROR", "message": "I could not load appointment times."},
        ) from exc
    if not slots:
        raise HTTPException(
            status_code=404,
            detail={"code": "NO_SLOTS_AVAILABLE", "message": "There are no current appointment times for that provider."},
        )

    existing_pending = get_pending_booking(session_id)
    if existing_pending:
        clear_pending_booking(session_id)

    updated = state.model_copy(update={
        "provider_options": [],
        "selected_provider_id": provider["provider_id"],
        "selected_provider_name": provider["name"],
        "selected_slot_id": None,
        "selected_slot_datetime": None,
        "pending_booking": False,
        "pending_booking_confirmed": False,
        "current_intent": "slot_search",
        "current_step": "pick_time",
        "last_tool_name": "get_available_slots",
    })
    updated = _persist_action_state(db_pk, updated)

    log_analytics_event(
        event_type="provider_selected",
        data={"session_id": session_id, "provider_id": provider["provider_id"]},
    )
    log_analytics_event(
        event_type="slot_search_completed",
        data={"session_id": session_id, "provider_id": provider["provider_id"], "slot_count": len(slots)},
    )
    return provider, slots, updated


@app.post("/agent/action/select-provider", response_model=MessageResponse)
def select_provider_action(body: ProviderActionRequest):
    """Select a provider card and return fresh appointment slots without an LLM."""
    with _action_context(body.session_id) as turn_id:
        db_pk, state = _require_action_state(body.session_id)
        provider, slots, updated = _select_provider_and_slots(
            body.session_id, db_pk, state, body.provider_id
        )

        return MessageResponse(
            reply_text=f"I selected {provider['name']}. Choose an available appointment time.",
            structured_data={
                "type": "get_available_slots",
                "data": slots,
                "provider": provider,
            },
            turn_id=turn_id,
            intent="slot_search",
            session_state=_public_session_state(updated),
            ui_actions=[],
        )


@app.post("/agent/action/select-slot", response_model=MessageResponse)
def select_slot_action(body: SlotActionRequest):
    """Select a fresh slot and create a pending, unconfirmed booking."""
    with _action_context(body.session_id) as turn_id:
        db_pk, state = _require_action_state(body.session_id)
        provider_id = state.selected_provider_id
        if provider_id is None:
            raise HTTPException(
                status_code=409,
                detail={"code": "INVALID_ACTION", "message": "Please select a provider before choosing a time."},
            )

        try:
            slot = _get_available_slot(body.slot_id, provider_id=provider_id)
        except Exception as exc:
            raise HTTPException(
                status_code=409,
                detail={"code": "SLOT_ALREADY_BOOKED", "message": "That appointment time is no longer available."},
            ) from exc

        procedure_code = state.procedure_code or "CPT-99213"
        pending = register_pending_booking(
            session_id=body.session_id,
            member_id=state.member_id,
            provider_id=provider_id,
            slot_id=body.slot_id,
            procedure_code=procedure_code,
            provider_name=state.selected_provider_name,
            slot_datetime=slot.get("datetime"),
        )
        if not pending:
            raise HTTPException(
                status_code=409,
                detail={"code": "INVALID_ACTION", "message": "Please choose a different appointment time."},
            )

        updated = state.model_copy(update={
            "selected_slot_id": body.slot_id,
            "selected_slot_datetime": slot.get("datetime"),
            "procedure_code": procedure_code,
            "pending_booking": True,
            "pending_booking_confirmed": False,
            "current_intent": "booking_request",
            "current_step": "confirm",
            "last_tool_name": "select_slot",
        })
        updated = _persist_action_state(db_pk, updated)
        pending_data = pending.as_dict()

        log_analytics_event(
            event_type="slot_selected",
            data={"session_id": body.session_id, "slot_id": body.slot_id, "provider_id": provider_id},
        )
        log_analytics_event(
            event_type="booking_confirmation_requested",
            data={"session_id": body.session_id, "provider_id": provider_id, "slot_id": body.slot_id},
        )

        return MessageResponse(
            reply_text=(
                f"I have {state.selected_provider_name or 'the selected provider'} at "
                f"{format_datetime_for_user(slot.get('datetime')) or slot.get('datetime_display') or 'the selected time'} ready to confirm. "
                "Nothing has been booked yet. Say yes to give final confirmation."
                + (
                    " You can ask me to check coverage before confirming."
                    if not state.coverage_checked
                    else ""
                )
            ),
            structured_data={
                "type": "book_appointment",
                "data": {
                    "status": "confirmation_required",
                    "booked": False,
                    "pending_booking": pending_data,
                },
            },
            turn_id=turn_id,
            intent="booking_request",
            session_state=_public_session_state(updated),
            ui_actions=[],
        )


@app.post("/agent/action/confirm-booking", response_model=MessageResponse)
def confirm_booking_action(body: BookingActionRequest):
    """Confirm and execute exactly the pending booking, without LLM interpretation."""
    with _action_context(body.session_id) as turn_id:
        db_pk, state = _require_action_state(body.session_id)
        pending = get_pending_booking(body.session_id)
        if not pending:
            raise HTTPException(
                status_code=409,
                detail={"code": "BOOKING_CONFIRMATION_REQUIRED", "message": "Please select an appointment first."},
            )
        try:
            confirm_pending_booking(body.session_id)
            booking_result = execute_confirmed_booking(body.session_id, _book_appointment)
        except BookingConfirmationRequired as exc:
            raise HTTPException(
                status_code=409,
                detail={"code": "BOOKING_CONFIRMATION_REQUIRED", "message": str(exc)},
            ) from exc
        except BookingStateError as exc:
            raise HTTPException(
                status_code=409,
                detail={"code": "SLOT_ALREADY_BOOKED", "message": str(exc)},
            ) from exc
        except ValueError as exc:
            message = str(exc)
            code = "SLOT_ALREADY_BOOKED" if "booked" in message.lower() else "DATABASE_ERROR"
            raise HTTPException(status_code=409 if code == "SLOT_ALREADY_BOOKED" else 503,
                                detail={"code": code, "message": "That appointment time is no longer available." if code == "SLOT_ALREADY_BOOKED" else "I could not complete the booking."}) from exc

        tool_results = [{
            "tool": "book_appointment",
            "args": {
                "member_id": pending.member_id,
                "provider_id": pending.provider_id,
                "slot_id": pending.slot_id,
                "procedure_code": pending.procedure_code,
            },
            "result": booking_result,
        }]
        updated = _sync_state_after_turn(
            db_pk,
            state,
            IntentDecision("booking_confirmation", 1.0, reason="deterministic UI confirmation"),
            "Confirm appointment",
            tool_results,
        )
        log_analytics_event(event_type="booking_confirmation_accepted", data={"session_id": body.session_id})
        log_analytics_event(event_type="booking_completed", data={"session_id": body.session_id})

        details = booking_result.get("confirmation_details") or {}
        confirmation_time = format_datetime_for_user(details.get("datetime")) or "the selected time"
        return MessageResponse(
            reply_text=(
                f"Your appointment is confirmed with {details.get('provider_name', 'the selected provider')} "
                f"for {confirmation_time}. Confirmation number {booking_result.get('appointment_id')}."
            ),
            structured_data={"type": "book_appointment", "data": booking_result},
            turn_id=turn_id,
            intent="booking_confirmation",
            session_state=_public_session_state(updated),
            ui_actions=[{"type": "done", "label": "Done"}],
        )


@app.post("/agent/action/change-time", response_model=MessageResponse)
def change_time_action(body: BookingActionRequest):
    """Clear the pending slot while retaining the selected provider."""
    with _action_context(body.session_id) as turn_id:
        db_pk, state = _require_action_state(body.session_id)
        clear_pending_booking(body.session_id)
        updated = clear_pending_booking_state(body.session_id)
        updated = _persist_action_state(db_pk, updated)
        log_analytics_event(event_type="booking_change_requested", data={"session_id": body.session_id})
        return MessageResponse(
            reply_text="The pending time was cleared. Choose another available appointment time.",
            structured_data=None,
            turn_id=turn_id,
            intent="booking_change",
            session_state=_public_session_state(updated),
            ui_actions=[],
        )


@app.post("/agent/action/cancel-booking", response_model=MessageResponse)
def cancel_booking_action(body: BookingActionRequest):
    """Cancel a pending selection without touching appointment records."""
    with _action_context(body.session_id) as turn_id:
        db_pk, state = _require_action_state(body.session_id)
        clear_pending_booking(body.session_id)
        updated = clear_pending_booking_state(body.session_id)
        updated = _persist_action_state(db_pk, updated)
        log_analytics_event(event_type="booking_cancelled", data={"session_id": body.session_id})
        return MessageResponse(
            reply_text="The pending appointment was cancelled. No appointment was booked.",
            structured_data=None,
            turn_id=turn_id,
            intent="booking_change",
            session_state=_public_session_state(updated),
            ui_actions=[],
        )
