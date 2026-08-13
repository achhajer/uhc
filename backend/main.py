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
import base64
import re
import time
import logging
import inspect
import math
from collections.abc import Mapping
from queue import Empty, Queue
from threading import Event, RLock, Thread, Timer
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
from typing import Any, Callable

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
    active_member_id,
    generate_evidence_response,
)
from tts import (
    CACHEABLE_TTS_PHRASES,
    GoogleStreamingTTSError,
    get_last_tts_metrics,
    get_google_streaming_tts,
    get_streaming_audio_encoding,
    get_streaming_audio_mime_type,
    get_tts_phrase_config,
    get_tts_mode,
    reset_last_tts_metrics,
    synthesize_speech,
)

# Keep the unauthenticated opening response in one exact static template so
# it is both deterministic and eligible for the Google-TTS allow-list cache.
INITIAL_GREETING_AUTH_PROMPT = CACHEABLE_TTS_PHRASES[0]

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
from datetime_format import (
    format_datetime_for_user,
    normalize_datetime_text,
    reset_display_timezone,
    set_display_timezone,
)
from privacy import (
    REDACTED_VERIFICATION_INPUT,
    is_sensitive_auth_turn,
    redact_sensitive_user_text,
    sanitize_log_payload,
)
from safety import EMERGENCY_REPLY, detect_emergency
from tools import (
    authenticate_member as _authenticate_member,
    book_appointment as _book_appointment,
    check_coverage as _check_coverage,
    estimate_cost as _estimate_cost,
    find_innetwork_providers as _find_innetwork_providers,
    get_member_profile as _get_member_profile,
    get_available_slot as _get_available_slot,
    get_available_slots as _get_available_slots,
    get_provider as _get_provider,
    match_specialist as _match_specialist,
    resolve_procedure_alias as _resolve_procedure_alias,
    _normalize_digits,
    _session_pk_map as _tools_session_pk_map,
)
from procedure_resolver import (
    clarification_query_for_procedure,
    describe_procedure_code,
)
from errors import error_from_http_detail, error_payload
from insurance_faq import (
    GENERAL_INSURANCE_FAQ,
    MEMBER_BENEFITS,
    answer_general_insurance_question,
    answer_member_insurance_question,
    classify_insurance_question,
)
from intent_router import (
    IntentDecision,
    current_step_for_intent,
    is_simple_greeting,
    route_intent,
    routing_category_for_intent,
)
from provider_selection import mentions_provider_choice, resolve_provider_choice
from session_state import (
    AgentSessionState,
    apply_turn_result,
    default_session_state,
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
    AuthenticatedPlanSession,
    authenticated_plan_context_from_row,
    get_cached_authenticated_plan_session,
    remember_authenticated_plan_session,
)
from rag.evidence import build_evidence
from rag.models import RagResult
from rag.router import classify_rag_need
from db_metrics import (
    bind_db_metrics,
    db_query_context,
    db_metrics_snapshot,
    get_db_query_context,
    instrument_supabase_client,
    record_state_write_decision,
    start_db_metrics,
    stop_db_metrics,
)

# ---------------------------------------------------------------------------
# Supabase client (for conversation_sessions persistence)
# ---------------------------------------------------------------------------
_supabase: Client = instrument_supabase_client(
    create_client(
        os.environ["SUPABASE_URL"],
        os.environ["SUPABASE_KEY"],
    )
)

# ---------------------------------------------------------------------------
# In-memory map: string session_id (API) -> integer DB primary key
# ---------------------------------------------------------------------------
_db_session_pk: dict[str, int] = {}
_session_member_id: dict[str, int] = {}
_auth_stage: dict[str, str] = {}
# Last-four verification input is kept only in process memory until the birth
# year arrives. It is never persisted or included in response metadata/logs.
_pending_auth_ssn: dict[str, str] = {}
# Fingerprints of the last state successfully written for each API session.
# This is only an optimization hint.  A cold process still hydrates from
# Supabase, so restart/recovery semantics remain database-backed.
_persisted_state_fingerprints: dict[str, tuple[int, str]] = {}
# Warm transcript data is trusted only after it has been hydrated from or
# successfully written to the server-owned Supabase row.  The client never
# supplies transcript content, member identity, or plan identity.
_transcript_cache: dict[tuple[int, int], list[dict[str, Any]]] = {}
_transcript_cache_locks: dict[tuple[int, int], RLock] = {}
_transcript_cache_guard = RLock()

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
    client_timezone: str | None = None


class ProviderActionRequest(BaseModel):
    session_id: str
    provider_id: int
    client_timezone: str | None = None


class SlotActionRequest(BaseModel):
    session_id: str
    slot_id: int
    client_timezone: str | None = None


class BookingActionRequest(BaseModel):
    session_id: str
    client_timezone: str | None = None


class RagDebugRequest(BaseModel):
    session_id: str
    query: str


class ClientLatencyRequest(BaseModel):
    session_id: str
    turn_id: str
    metric: str
    duration_ms: float = Field(ge=0)
    input_mode: str = "typed"


class ClientAudioTraceRequest(BaseModel):
    session_id: str
    turn_id: str
    trace: dict[str, Any] = Field(default_factory=dict)
    input_mode: str = "typed"


class MessageResponse(BaseModel):
    reply_text: str
    structured_data: dict | None = None   # member_card or tool result + type tag
    turn_id: str | None = None            # for frontend latency correlation
    audio_content: str | None = None      # base64-encoded MP3 from Google Cloud TTS; omitted when deferred
    intent: str | None = None
    session_state: dict[str, Any] | None = None
    ui_actions: list[dict[str, str]] = Field(default_factory=list)
    safety_flags: list[str] = Field(default_factory=list)
    rag_used: bool = False
    sources: list[dict[str, Any]] = Field(default_factory=list)
    timing: dict[str, Any] | None = None


class TtsRequest(BaseModel):
    text: str = Field(min_length=1, max_length=4000)
    session_id: str | None = None
    turn_id: str | None = None


class TtsResponse(BaseModel):
    audio_content: str
    provider: str = "google_cloud_tts"
    timing: dict[str, float] = Field(default_factory=dict)
    cache_hit: bool = False
    cacheable: bool = False
    external_api_calls: int = 0


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _state_fingerprint(state: AgentSessionState) -> str:
    """Create a stable, non-sensitive comparison key for persisted state."""
    return json.dumps(
        state_to_dict(state),
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )


def _remember_persisted_state(db_pk: int, state: AgentSessionState) -> None:
    _persisted_state_fingerprints[state.session_id] = (
        int(db_pk),
        _state_fingerprint(state),
    )


def _transcript_cache_key(db_pk: int) -> tuple[int, int]:
    """Scope a warm cache to this process's trusted Supabase client and row."""
    return id(_supabase), int(db_pk)


def _transcript_lock(db_pk: int) -> RLock:
    key = _transcript_cache_key(db_pk)
    with _transcript_cache_guard:
        return _transcript_cache_locks.setdefault(key, RLock())


def _remember_authenticated_plan_context(
    session_id: str,
    auth_result: Mapping[str, Any] | None,
) -> None:
    """Cache plan identity only from a successful server auth/profile result."""
    if not isinstance(auth_result, Mapping) or not auth_result.get("authenticated"):
        return
    db_session_id = _db_session_pk.get(session_id)
    if db_session_id is None:
        return
    try:
        member_id = int(auth_result["member_id"])
        context = authenticated_plan_context_from_row(
            session_id=session_id,
            db_session_id=int(db_session_id),
            member_id=member_id,
            plan_row=auth_result,
        )
    except (KeyError, TypeError, ValueError, RagError):
        # Older auth deployments may not return migration-005 identity
        # fields.  The RAG resolver will use its authoritative DB fallback.
        return
    remember_authenticated_plan_session(session_id, context)


def _cached_authenticated_plan_context(
    session_id: str,
    ttl_ms: int,
) -> AuthenticatedPlanSession | None:
    """Read the server-side identity cache; never read identity from a request."""
    return get_cached_authenticated_plan_session(
        session_id,
        db_session_id=_db_session_pk.get(session_id),
        member_id=_session_member_id.get(session_id),
        ttl_ms=ttl_ms,
    )


def _get_or_create_db_session(session_id: str) -> int:
    """
    Return the integer DB primary key for this session.
    Creates a new unauthenticated conversation_sessions row if missing.
    """
    if session_id in _db_session_pk:
        _tools_session_pk_map[session_id] = _db_session_pk[session_id]
        return _db_session_pk[session_id]

    initial_state = default_session_state(session_id)
    insert_payload = {
        # These values are server-owned.  No member_id/plan_id from the
        # browser is accepted during session creation.
        "member_id":       None,
        "authenticated":   False,
        "auth_attempts":   0,
        "transcript_json": [],
        "state_json":      state_to_dict(initial_state),
    }
    try:
        # Supabase returns the inserted row here.  Hydrating from that result
        # avoids the old INSERT -> SELECT state_json -> UPDATE default state
        # sequence on every cold session.
        with db_query_context(
            stage="session_resolution",
            blocking_first_audio=True,
            result_needed_by_next_stage=True,
            critical_path=True,
        ):
            res = (
                _supabase.table("conversation_sessions")
                .insert(insert_payload)
                .select("session_id, state_json, authenticated, member_id")
                .execute()
            )
    except Exception as exc:
        # Deployments that have not applied migration_002 yet can still create
        # a session.  Only fall back for a clearly missing state_json column;
        # do not retry ambiguous network/database failures that may have
        # already committed the INSERT.
        error_text = str(exc).lower()
        if "state_json" not in error_text and "schema cache" not in error_text:
            raise
        with db_query_context(
            stage="session_resolution",
            blocking_first_audio=True,
            result_needed_by_next_stage=True,
            critical_path=True,
        ):
            res = (
                _supabase.table("conversation_sessions")
                .insert({key: value for key, value in insert_payload.items() if key != "state_json"})
                .execute()
            )

    if not res.data:
        raise RuntimeError("Supabase did not return the created conversation session.")
    row = res.data[0]
    pk = row["session_id"]
    _db_session_pk[session_id] = pk
    # The fallback search_plan_knowledge tool uses the same server-side
    # mapping, never a plan_id supplied by the model or browser.
    _tools_session_pk_map[session_id] = pk
    returned_state = row.get("state_json") if isinstance(row, dict) else None
    state = load_session_state(
        session_id,
        persisted=(
            returned_state
            if isinstance(returned_state, dict) and returned_state
            else state_to_dict(initial_state)
        ),
    )
    _remember_persisted_state(pk, state)
    _transcript_cache[_transcript_cache_key(pk)] = []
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
        with db_query_context(
            stage="state_hydration",
            blocking_first_audio=True,
            result_needed_by_next_stage=True,
            critical_path=True,
        ):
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


def _persist_session_state(
    db_pk: int,
    state: AgentSessionState,
    *,
    stage: str | None = None,
    blocking_first_audio: bool | None = None,
    result_needed_by_next_stage: bool | None = None,
    critical_path: bool | None = None,
) -> bool | None:
    """Persist safe workflow metadata without making state a hard DB dependency."""
    fingerprint = _state_fingerprint(state)
    previous = _persisted_state_fingerprints.get(state.session_id)
    if (
        previous == (int(db_pk), fingerprint)
        and _db_session_pk.get(state.session_id) == int(db_pk)
    ):
        # Warm-session no-op: the exact state is already durable.
        return False
    try:
        active_context = get_db_query_context()
        if stage is None:
            stage = (
                active_context.stage
                if active_context.stage != "unclassified"
                else "state_persist"
            )
        if blocking_first_audio is None:
            blocking_first_audio = (
                active_context.blocking_first_audio
                if active_context.stage != "unclassified"
                else True
            )
        if result_needed_by_next_stage is None:
            result_needed_by_next_stage = (
                active_context.result_needed_by_next_stage
                if active_context.stage != "unclassified"
                else True
            )
        if critical_path is None:
            critical_path = (
                active_context.critical_path
                if active_context.stage != "unclassified"
                else True
            )
        query_context = (
            nullcontext()
            if active_context.stage != "unclassified"
            else db_query_context(
                stage=stage,
                blocking_first_audio=blocking_first_audio,
                result_needed_by_next_stage=result_needed_by_next_stage,
                critical_path=critical_path,
            )
        )
        with query_context:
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
        return None
    _persisted_state_fingerprints[state.session_id] = (int(db_pk), fingerprint)
    return True


def _ensure_session_state(session_id: str, db_pk: int) -> AgentSessionState:
    """Hydrate state once per API session and synchronize legacy auth caches."""
    if has_session_state(session_id):
        state = get_session_state(session_id)
    else:
        persisted = _read_persisted_state(db_pk)
        state = load_session_state(session_id, persisted=persisted)
        if persisted is not None and persisted == state_to_dict(state):
            _remember_persisted_state(db_pk, state)
        else:
            # Existing rows created before migration_002, or rows with an
            # empty state_json, are initialized once and then cached.
            _persist_session_state(db_pk, state)

    legacy_member_id = _session_member_id.get(session_id)
    if legacy_member_id is not None and (
        not state.authenticated or state.member_id != legacy_member_id
    ):
        # The process-local member cache is authoritative once authentication
        # has succeeded. Promote it back into structured state before routing
        # so a later turn cannot fall into the pre-auth graph.
        state = save_session_state(
            state.model_copy(
                update={
                    "authenticated": True,
                    "member_id": legacy_member_id,
                    "auth_stage": "complete",
                    "current_step": (
                        "understand_need"
                        if state.current_step == "verify"
                        else state.current_step
                    ),
                }
            )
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


def _fast_greeting_response(
    body: MessageRequest,
    turn_id: str,
    request_started: float,
    path: str = "message",
) -> MessageResponse:
    """Answer a pure greeting without DB, LLM, or cloud-TTS latency.

    Google Cloud TTS is requested by the frontend after this immediate text
    response. The configured stream path uses the bidirectional client; the
    compatibility path uses ``/agent/tts``.
    """
    state = get_session_state(body.session_id)
    member_id = _session_member_id.get(body.session_id)
    if member_id is not None and not state.authenticated:
        state = save_session_state(
            state.model_copy(
                update={
                    "authenticated": True,
                    "member_id": member_id,
                    "auth_stage": "complete",
                }
            )
        )

    authenticated = bool(state.authenticated)
    if not authenticated:
        # A greeting starts the unauthenticated workflow at the verification
        # gate.  This is memory-only state and does not create a DB session.
        state = save_session_state(
            state.model_copy(
                update={
                    "authenticated": False,
                    "current_intent": "auth",
                    "current_step": "verify",
                }
            )
        )
    intent = "general_help" if authenticated else "auth"
    reply_text = (
        "Hi. How can I help with your benefits today?"
        if authenticated
        else INITIAL_GREETING_AUTH_PROMPT
    )
    elapsed_ms = round((time.perf_counter() - request_started) * 1000.0, 2)
    log_latency_event(
        "routing_end",
        session_id=body.session_id,
        duration_ms=elapsed_ms,
        status="success",
        path=path,
        intent=intent,
        rag_mode="structured_only",
        fast_path="simple_greeting",
    )
    log_analytics_event(
        event_type="intent_classified",
        data={"session_id": body.session_id, "intent": intent},
    )
    log_analytics_event(
        event_type="rag_route",
        data={
            "session_id": body.session_id,
            "use_rag": False,
            "mode": "structured_only",
            "reason": "simple_greeting_fast_path",
        },
    )
    log_latency_event(
        "first_text",
        session_id=body.session_id,
        duration_ms=elapsed_ms,
        status="success",
        path=path,
        fast_path="simple_greeting",
    )
    log_analytics_event(
        event_type="agent_turn",
        data={
            "session_id": body.session_id,
            "intent": intent,
            "user_text_len": len(body.text),
            "reply_text_len": len(reply_text),
            "tools_called": [],
            "tool_count": 0,
            "db_session_ms": 0.0,
            "db_ms": 0.0,
            **db_metrics_snapshot(),
            "agent_turn_ms": 0.0,
            "routing_ms": elapsed_ms,
            "llm_ms": 0.0,
            "ttft_ms": 0.0,
            "tool_ms": 0.0,
            "first_text_ms": elapsed_ms,
            "tts_ms": 0.0,
            "tts_lookup_ms": 0.0,
            "tts_api_ms": 0.0,
            "total_duration_ms": elapsed_ms,
            "total_backend_ms": elapsed_ms,
            "rag_used": False,
            "input_mode": body.client_input_mode,
            "frontend_fetch_latency_ms": (
                round(time.time() * 1000 - body.client_started_at_ms, 2)
                if body.client_started_at_ms
                else None
            ),
            "fast_path": "simple_greeting",
        },
    )
    log_latency_event(
        "response_complete",
        session_id=body.session_id,
        duration_ms=elapsed_ms,
        status="success",
        path=path,
        response_kind="message",
        rag_used=False,
        first_text_ms=elapsed_ms,
        tts_ms=0.0,
        tts_lookup_ms=0.0,
        tts_api_ms=0.0,
        total_backend_ms=elapsed_ms,
        fast_path="simple_greeting",
        **db_metrics_snapshot(),
    )
    db_timing = db_metrics_snapshot()
    return MessageResponse(
        reply_text=reply_text,
        turn_id=turn_id,
        intent=intent,
        session_state=_public_session_state(state),
        ui_actions=_ui_actions_for(state),
        rag_used=False,
        sources=[],
        timing={
            "db_session_ms": 0.0,
            "db_ms": 0.0,
            **db_timing,
            "routing_ms": elapsed_ms,
            "agent_turn_ms": 0.0,
            "llm_ms": 0.0,
            "ttft_ms": 0.0,
            "tool_ms": 0.0,
            "first_text_ms": elapsed_ms,
            "tts_ms": 0.0,
            "tts_lookup_ms": 0.0,
            "tts_api_ms": 0.0,
            "total_duration_ms": elapsed_ms,
            "total_backend_ms": elapsed_ms,
        },
    )


def _deterministic_auth_turn(
    session_id: str,
    text: str,
    state: AgentSessionState,
) -> tuple[str, list[dict[str, Any]], AgentSessionState, float]:
    """Handle common two-step verification inputs without an LLM call."""
    stage = _auth_stage.get(session_id) or state.auth_stage or "awaiting_ssn"
    digits = _normalize_digits(text)

    if stage != "awaiting_birth_year":
        if len(digits) < 4:
            _auth_stage[session_id] = "awaiting_ssn"
            return (
                "Before I can discuss benefits, please tell me the last 4 digits of your SSN.",
                [],
                state.model_copy(update={"auth_stage": "awaiting_ssn"}),
                0.0,
            )
        last4 = digits[-4:]
        _pending_auth_ssn[session_id] = last4
        _auth_stage[session_id] = "awaiting_birth_year"
        return (
            "Thank you. What year were you born?",
            [],
            state.model_copy(update={"auth_stage": "awaiting_birth_year"}),
            0.0,
        )

    last4 = _pending_auth_ssn.get(session_id)
    if not last4:
        _auth_stage[session_id] = "awaiting_ssn"
        return (
            "Please tell me the last 4 digits of your SSN first.",
            [],
            state.model_copy(update={"auth_stage": "awaiting_ssn"}),
            0.0,
        )

    year_digits = digits[-4:] if len(digits) >= 4 else ""
    try:
        year = int(year_digits)
    except ValueError:
        year = 0
    if not 1900 <= year <= datetime.now(timezone.utc).year:
        return (
            "Please tell me your four-digit birth year.",
            [],
            state.model_copy(update={"auth_stage": "awaiting_birth_year"}),
            0.0,
        )

    tool_started = time.perf_counter()
    result = _authenticate_member(session_id, last4, year)
    tool_ms = (time.perf_counter() - tool_started) * 1000.0
    tool_results = [
        {
            "tool": "authenticate_member",
            "args": {
                "session_id": session_id,
                "last4_ssn_spoken": last4,
                "birth_year_spoken": year,
            },
            "result": result,
        }
    ]
    _pending_auth_ssn.pop(session_id, None)
    if result.get("authenticated"):
        try:
            _session_member_id[session_id] = int(result["member_id"])
        except (KeyError, TypeError, ValueError):
            pass
        _remember_authenticated_plan_context(session_id, result)
        _auth_stage[session_id] = "complete"
        name = result.get("name") or "there"
        plan_name = result.get("plan_name") or "your plan"
        reply = f"Hi {name}, how can I help with your {plan_name} benefits today?"
        next_state = state.model_copy(update={"auth_stage": "complete"})
    elif result.get("locked"):
        _auth_stage[session_id] = "awaiting_ssn"
        reply = (
            "I couldn't verify your account after several attempts. "
            "Please contact a representative for help."
        )
        next_state = state.model_copy(update={"auth_stage": "awaiting_ssn"})
    else:
        _auth_stage[session_id] = "awaiting_ssn"
        reply = (
            "I'm sorry, those details did not match your account. "
            "Please try again with your last 4 SSN digits."
        )
        next_state = state.model_copy(update={"auth_stage": "awaiting_ssn"})
    return reply, tool_results, next_state, tool_ms


def _format_currency(value: Any) -> str:
    """Format a numeric benefit amount for concise spoken output."""
    try:
        amount = float(value)
    except (TypeError, ValueError):
        return "$0"
    if amount.is_integer():
        return f"${amount:,.0f}"
    return f"${amount:,.2f}"


def _run_structured_benefit_turn(
    session_id: str,
    intent: str,
    procedure_code: str,
) -> tuple[str, list[dict[str, Any]], dict[str, float]]:
    """Answer exact coverage/cost questions with structured tools only.

    These values are authoritative database operations. Sending them through
    the conversational model adds latency and creates an unnecessary failure
    mode for questions that do not need natural-language reasoning.
    """
    started = time.perf_counter()
    member_id = _session_member_id.get(session_id)
    if member_id is None:
        return (
            "I could not verify your member details, so I do not want to guess. Please try again.",
            [],
            {"llm_ms": 0.0, "ttft_ms": 0.0, "tool_ms": 0.0},
        )

    tool_results: list[dict[str, Any]] = []
    try:
        profile = _get_member_profile(int(member_id))
        tool_results.append(
            {
                "tool": "get_member_profile",
                "args": {"member_id": int(member_id)},
                "result": profile,
            }
        )
        coverage = _check_coverage(int(profile["plan_id"]), procedure_code)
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

        description = str(coverage.get("description") or procedure_code)
        if not coverage.get("is_covered"):
            reply = f"No, {description} is not covered under your plan."
        elif intent == "cost_estimate":
            procedure = describe_procedure_code(procedure_code) or {}
            typical_cost = procedure.get("typical_cost")
            if typical_cost is None:
                reply = (
                    f"{description} is covered. To estimate your responsibility, "
                    "please tell me the expected billed amount."
                )
            else:
                cost = _estimate_cost(
                    int(member_id), procedure_code, float(typical_cost)
                )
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
                member_pays = cost.get(
                    "estimated_member_responsibility", cost.get("member_pays")
                )
                reply = (
                    f"For an estimated billed amount of {_format_currency(typical_cost)}, "
                    f"your estimated responsibility is {_format_currency(member_pays)}. "
                    "This is an estimate based on your deductible and plan cost sharing."
                )
        elif coverage.get("cost_sharing_type") == "copay":
            reply = (
                f"Yes, {description} is covered. Your cost share is "
                f"a {_format_currency(coverage.get('copay_amount'))} copay."
            )
        else:
            percentage = coverage.get("coinsurance_pct")
            reply = (
                f"Yes, {description} is covered. Your cost share is "
                f"{float(percentage or 0):g}% coinsurance."
            )

        if coverage.get("requires_preauth"):
            reply += " Prior authorization is required."
    except Exception:
        log.exception("Structured benefit lookup failed")
        return (
            "I could not retrieve the exact plan result right now, so I do not want to guess. Please try again.",
            tool_results,
            {
                "llm_ms": 0.0,
                "ttft_ms": 0.0,
                "tool_ms": (time.perf_counter() - started) * 1000.0,
            },
        )

    return (
        reply,
        tool_results,
        {
            "llm_ms": 0.0,
            "ttft_ms": 0.0,
            "tool_ms": (time.perf_counter() - started) * 1000.0,
        },
    )


def _run_member_insurance_turn(
    session_id: str,
    text: str,
    faq_question: Any | None = None,
) -> tuple[str, list[dict[str, Any]], dict[str, float]]:
    """Answer personal terminology questions from the existing member tool."""
    started = time.perf_counter()
    question = faq_question or classify_insurance_question(text)
    if question is None or question.intent != MEMBER_BENEFITS:
        return (
            "I could not identify the member benefit you want me to check.",
            [],
            {"llm_ms": 0.0, "ttft_ms": 0.0, "tool_ms": 0.0},
        )

    state = get_session_state(session_id)
    member_id = _session_member_id.get(session_id) or state.member_id
    if member_id is None:
        return (
            "I could not verify your member details, so I do not want to guess. Please try again.",
            [],
            {"llm_ms": 0.0, "ttft_ms": 0.0, "tool_ms": 0.0},
        )

    tool_results: list[dict[str, Any]] = []
    try:
        profile = _get_member_profile(int(member_id))
        tool_results.append(
            {
                "tool": "get_member_profile",
                "args": {"member_id": int(member_id)},
                "result": profile,
            }
        )
        reply = answer_member_insurance_question(question, profile)
    except Exception:
        log.exception("Member insurance FAQ lookup failed")
        tool_results.append(
            {
                "tool": "get_member_profile",
                "args": {"member_id": int(member_id)},
                "result": {"status": "unavailable"},
            }
        )
        reply = (
            f"{answer_general_insurance_question(question)} "
            "I could not retrieve your current member benefits right now, so I do not want to guess."
        )

    return (
        reply,
        tool_results,
        {
            "llm_ms": 0.0,
            "ttft_ms": 0.0,
            "tool_ms": (time.perf_counter() - started) * 1000.0,
        },
    )


_PROVIDER_SPECIALTY_ALIASES: tuple[tuple[str, str], ...] = (
    ("orthopaedic", "Orthopedics"),
    ("orthopedic", "Orthopedics"),
    ("bone doctor", "Orthopedics"),
    ("cardiologist", "Cardiology"),
    ("heart doctor", "Cardiology"),
    ("dermatologist", "Dermatology"),
    ("skin doctor", "Dermatology"),
    ("neurologist", "Neurology"),
    ("nerve doctor", "Neurology"),
    ("primary care", "General Practice"),
    ("family doctor", "General Practice"),
    ("family medicine", "General Practice"),
    ("general practitioner", "General Practice"),
    ("general practice", "General Practice"),
)
_PROVIDER_CITY_ALIASES: tuple[tuple[str, str], ...] = (
    ("scottsdale", "Scottsdale"),
    ("phoenix", "Phoenix"),
    ("tempe", "Tempe"),
)


def _resolve_provider_search_request(
    text: str,
    state: AgentSessionState,
) -> dict[str, str] | None:
    """Resolve only explicit specialty-and-city searches without an LLM.

    A generic "find a doctor" request remains on the conversational path so
    the assistant can ask the member what kind of care they need.  This fast
    path is deliberately conservative and never invents a specialty or city.
    """
    normalized = re.sub(r"[^a-z0-9 ]", " ", (text or "").lower())
    normalized = re.sub(r"\s+", " ", normalized).strip()
    specialty = state.specialty
    for alias, canonical in _PROVIDER_SPECIALTY_ALIASES:
        if re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", normalized):
            specialty = canonical
            break
    city = state.city
    for alias, canonical in _PROVIDER_CITY_ALIASES:
        if re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", normalized):
            city = canonical
            break
    if not specialty or not city:
        return None
    if not any(
        phrase in normalized
        for phrase in ("find", "search", "show", "near", "in network", "in-network")
    ):
        return None
    if not any(
        phrase in normalized
        for phrase in ("provider", "providers", "doctor", "doctors")
    ):
        return None
    return {"specialty": specialty, "city": city}


def _is_verification_status_question(text: str) -> bool:
    """Recognize a narrow post-auth question that needs no model reasoning."""
    normalized = re.sub(r"[^a-z0-9 ]", " ", (text or "").lower())
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return any(
        phrase in normalized
        for phrase in (
            "am i verified",
            "is my account verified",
            "has my account been verified",
            "did you verify me",
            "have you verified me",
        )
    )


def _is_reverification_request(text: str) -> bool:
    """Detect a model reply that incorrectly asks an authenticated member to verify again."""
    normalized = re.sub(r"[^a-z0-9 ]", " ", (text or "").lower())
    normalized = re.sub(r"\s+", " ", normalized).strip()
    if "already verified" in normalized:
        return False
    return any(
        phrase in normalized
        for phrase in (
            "last 4",
            "last four",
            "social security",
            "ssn",
            "birth year",
            "date of birth",
            "what year were you born",
            "verify your identity",
            "verify your account",
            "verification details",
            "authenticate your",
        )
    )


def _guard_post_auth_reply(reply_text: str, user_text: str, session_id: str) -> str:
    """Replace an unsafe re-verification request with a short safe correction."""
    if not _is_reverification_request(reply_text):
        return reply_text
    log.warning(
        "Blocked a post-auth re-verification reply for session=%s",
        session_id,
    )
    normalized_user_text = re.sub(r"[^a-z0-9 ]", " ", (user_text or "").lower())
    normalized_user_text = re.sub(r"\s+", " ", normalized_user_text).strip()
    if "mri" in normalized_user_text or "scan" in normalized_user_text:
        return (
            "Your membership is already verified. I can continue with your MRI request "
            "without asking for those details."
        )
    return (
        "Your membership is already verified. I can continue with your request "
        "without asking for those details."
    )


def _run_deterministic_symptom_turn(
    session_id: str,
    text: str,
) -> tuple[str, list[dict[str, Any]], dict[str, float]]:
    """Map an obvious symptom to a specialty without a conversational LLM call."""
    started = time.perf_counter()
    result = _match_specialist(text)
    specialty = result.get("specialty") or "General Practice"
    if result.get("is_emergency_flag"):
        reply = EMERGENCY_REPLY
    else:
        spoken_specialty = {
            "Orthopedics": "an orthopedic",
            "Cardiology": "a cardiology",
            "Dermatology": "a dermatology",
            "Neurology": "a neurology",
            "Ophthalmology": "an ophthalmology",
            "General Practice": "a primary-care",
        }.get(specialty, f"a {str(specialty).lower()}")
        reply = f"That sounds like something {spoken_specialty} specialist would look at."
    return (
        reply,
        [{
            "tool": "match_specialist",
            "args": {"symptom_description": text},
            "result": result,
        }],
        {
            "llm_ms": 0.0,
            "ttft_ms": 0.0,
            "tool_ms": (time.perf_counter() - started) * 1000.0,
        },
    )


def _run_first_slot_selection_turn(
    session_id: str,
    state: AgentSessionState,
) -> tuple[str, list[dict[str, Any]], dict[str, float]]:
    """Select the earliest current slot and stage it for explicit confirmation."""
    started = time.perf_counter()
    provider_id = state.selected_provider_id
    member_id = state.member_id or _session_member_id.get(session_id)
    if provider_id is None or member_id is None:
        return (
            "Please choose an in-network provider before selecting an appointment time.",
            [],
            {"llm_ms": 0.0, "ttft_ms": 0.0, "tool_ms": 0.0},
        )
    slots = _get_available_slots(int(provider_id))
    if not slots:
        return (
            "I could not find an available appointment time for that provider. Please choose another provider or ask for a representative.",
            [{
                "tool": "get_available_slots",
                "args": {"provider_id": int(provider_id)},
                "result": [],
            }],
            {
                "llm_ms": 0.0,
                "ttft_ms": 0.0,
                "tool_ms": (time.perf_counter() - started) * 1000.0,
            },
        )

    first_slot = slots[0]
    procedure_code = state.procedure_code or "CPT-99213"
    pending = register_pending_booking(
        session_id=session_id,
        member_id=int(member_id),
        provider_id=int(provider_id),
        slot_id=int(first_slot["slot_id"]),
        procedure_code=procedure_code,
        provider_name=state.selected_provider_name,
        slot_datetime=first_slot.get("datetime"),
    )
    pending_data = pending.as_dict() if pending else {}
    results = [{
        "tool": "get_available_slots",
        "args": {
            "provider_id": int(provider_id),
            "provider_name": state.selected_provider_name,
        },
        "result": slots,
    }]
    display_time = format_datetime_for_user(first_slot.get("datetime")) or first_slot.get("datetime_display") or "the first available time"
    reply = (
        f"The first available appointment with {state.selected_provider_name or 'the selected provider'} "
        f"is {display_time}. Nothing has been booked yet. Say yes to confirm."
    )
    return (
        reply,
        results,
        {
            "llm_ms": 0.0,
            "ttft_ms": 0.0,
            "tool_ms": (time.perf_counter() - started) * 1000.0,
        },
    )


_SLOT_MONTHS = {
    "jan": 1,
    "january": 1,
    "feb": 2,
    "february": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
}
_SLOT_MONTH_PATTERN = "|".join(
    sorted(_SLOT_MONTHS, key=len, reverse=True)
)
_SLOT_TIME_PATTERN = re.compile(
    r"\b(1[0-2]|0?[1-9])\s*(?::|\.)?\s*([0-5]\d)?\s*"
    r"(a\.?\s*m\.?|p\.?\s*m\.?)\b",
    re.IGNORECASE,
)


def _clock_parts(hour: int, minute: int, meridiem: str) -> tuple[int, int]:
    normalized_meridiem = re.sub(r"[^a-z]", "", meridiem.lower())
    if normalized_meridiem == "am":
        return hour % 12, minute
    return hour % 12 + 12, minute


def _requested_slot_parts(text: str) -> dict[str, int | None] | None:
    """Extract a conservative local date/time from a spoken slot choice."""
    normalized = (text or "").lower().replace("\u2019", "'")
    normalized = re.sub(r"[,.]", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()

    time_match = _SLOT_TIME_PATTERN.search(normalized)
    if not time_match:
        return None
    hour, minute = _clock_parts(
        int(time_match.group(1)),
        int(time_match.group(2) or 0),
        time_match.group(3),
    )

    month: int | None = None
    day: int | None = None
    month_first = re.search(
        rf"\b({_SLOT_MONTH_PATTERN})\s+(\d{{1,2}})(?:st|nd|rd|th)?\b",
        normalized,
    )
    day_first = re.search(
        rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+({_SLOT_MONTH_PATTERN})\b",
        normalized,
    )
    if month_first:
        month = _SLOT_MONTHS[month_first.group(1)]
        day = int(month_first.group(2))
    elif day_first:
        day = int(day_first.group(1))
        month = _SLOT_MONTHS[day_first.group(2)]
    else:
        # Support phrases such as "the 13th at 7:30 PM" when the offered
        # dates make the day unambiguous.
        day_only = re.search(
            r"\b(?:choose|select|on|for|the)\s+(\d{1,2})(?:st|nd|rd|th)?\b",
            normalized,
        )
        if day_only:
            day = int(day_only.group(1))

    if day is not None and not 1 <= day <= 31:
        return None
    return {"month": month, "day": day, "hour": hour, "minute": minute}


def _slot_display_parts(value: Any) -> tuple[int, int, int, int] | None:
    """Return month/day/hour/minute using the request's display timezone."""
    display = format_datetime_for_user(value) or ""
    match = re.search(
        r"\b[A-Za-z]{3}\s+([A-Za-z]+)\s+(\d{1,2})\s+at\s+"
        r"(\d{1,2})(?::(\d{2}))?\s+(AM|PM)\b",
        display,
        re.IGNORECASE,
    )
    if not match:
        return None
    month = _SLOT_MONTHS.get(match.group(1).lower())
    if month is None:
        return None
    hour, minute = _clock_parts(
        int(match.group(3)),
        int(match.group(4) or 0),
        match.group(5),
    )
    return month, int(match.group(2)), hour, minute


def _looks_like_slot_selection(text: str) -> bool:
    """Recognize a spoken date/time choice while a provider is selected."""
    if not _SLOT_TIME_PATTERN.search((text or "").lower()):
        return False
    normalized = re.sub(r"[^a-z0-9 ]", " ", (text or "").lower())
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return bool(
        re.search(
            rf"\b(?:{_SLOT_MONTH_PATTERN})\b|\b(?:choose|select|book|schedule|slot|appointment|time)\b",
            normalized,
        )
    )


def _run_deterministic_slot_selection_turn(
    session_id: str,
    text: str,
    state: AgentSessionState,
) -> tuple[str, list[dict[str, Any]], dict[str, float]]:
    """Match an offered local date/time and stage it for confirmation."""
    started = time.perf_counter()
    provider_id = state.selected_provider_id
    member_id = state.member_id or _session_member_id.get(session_id)
    provider_name = state.selected_provider_name or "the selected provider"
    if provider_id is None or member_id is None:
        return (
            "Please choose an in-network provider before selecting an appointment time.",
            [],
            {"llm_ms": 0.0, "ttft_ms": 0.0, "tool_ms": 0.0},
        )

    slots = _get_available_slots(int(provider_id))
    requested = _requested_slot_parts(text)
    matching_slots = []
    if requested:
        for slot in slots:
            parts = _slot_display_parts(slot.get("datetime"))
            if parts is None:
                continue
            month, day, hour, minute = parts
            if hour != requested["hour"] or minute != requested["minute"]:
                continue
            if requested["month"] is not None and month != requested["month"]:
                continue
            if requested["day"] is not None and day != requested["day"]:
                continue
            matching_slots.append(slot)

    slot_result = {
        "tool": "get_available_slots",
        "args": {
            "provider_id": int(provider_id),
            "provider_name": state.selected_provider_name,
        },
        "result": slots,
    }
    if len(matching_slots) != 1:
        reply = (
            f"I could not match that appointment time for {provider_name}. "
            "Please choose one of the available times shown."
            if slots
            else f"There are no current appointment times for {provider_name}."
        )
        return (
            reply,
            [slot_result],
            {
                "llm_ms": 0.0,
                "ttft_ms": 0.0,
                "tool_ms": (time.perf_counter() - started) * 1000.0,
            },
        )

    offered_slot = matching_slots[0]
    try:
        selected_slot = _get_available_slot(
            int(offered_slot["slot_id"]),
            provider_id=int(provider_id),
        )
    except Exception:
        return (
            f"That time is no longer available for {provider_name}. Please choose another time shown.",
            [slot_result],
            {
                "llm_ms": 0.0,
                "ttft_ms": 0.0,
                "tool_ms": (time.perf_counter() - started) * 1000.0,
            },
        )

    procedure_code = state.procedure_code or "CPT-99213"
    pending = register_pending_booking(
        session_id=session_id,
        member_id=int(member_id),
        provider_id=int(provider_id),
        slot_id=int(selected_slot["slot_id"]),
        procedure_code=procedure_code,
        provider_name=state.selected_provider_name,
        slot_datetime=selected_slot.get("datetime"),
    )
    pending_result = {
        "booked": False,
        "status": "confirmation_required",
        "error_code": "BOOKING_CONFIRMATION_REQUIRED",
        "message": "The appointment is ready. Ask the member to explicitly confirm before booking.",
        "pending_booking": pending.as_dict() if pending else None,
    }
    reply_time = format_datetime_for_user(selected_slot.get("datetime")) or "the selected time"
    reply = (
        f"I have {provider_name} on {reply_time} ready to confirm. "
        "Please say yes to book it."
    )
    return (
        reply,
        [slot_result, {
            "tool": "book_appointment",
            "args": {
                "member_id": int(member_id),
                "provider_id": int(provider_id),
                "slot_id": int(selected_slot["slot_id"]),
                "procedure_code": procedure_code,
            },
            "result": pending_result,
        }],
        {
            "llm_ms": 0.0,
            "ttft_ms": 0.0,
            "tool_ms": (time.perf_counter() - started) * 1000.0,
        },
    )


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
    faq_concept: str | None = None,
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
        faq_concept=faq_concept,
    )
    if updated.authenticated and updated.member_id is not None:
        _session_member_id[updated.session_id] = updated.member_id
    if updated.auth_stage:
        _auth_stage[updated.session_id] = updated.auth_stage
    saved = save_session_state(updated)
    previous_values = state_to_dict(state)
    persisted_entry = _persisted_state_fingerprints.get(saved.session_id)
    if persisted_entry is not None and int(persisted_entry[0]) == int(db_pk):
        try:
            decoded = json.loads(persisted_entry[1])
        except (TypeError, ValueError, json.JSONDecodeError):
            decoded = None
        if isinstance(decoded, dict):
            # Compare against the last server-confirmed state, not merely the
            # pre-routing object.  Deterministic auth/tool paths may already
            # have updated the in-memory object before this synchronization.
            previous_values = decoded
    updated_values = state_to_dict(saved)
    dirty_fields = sorted(
        key
        for key in set(previous_values) | set(updated_values)
        if previous_values.get(key) != updated_values.get(key)
    )
    with db_query_context(
        stage="state_persist",
        blocking_first_audio=False,
        result_needed_by_next_stage=False,
        critical_path=False,
    ):
        # Keep this call two-argument compatible with existing safety tests and
        # deployment hooks that replace the persistence function.
        write_performed = _persist_session_state(db_pk, saved)
    record_state_write_decision(
        skipped=write_performed is False,
        dirty_fields=dirty_fields,
    )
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
def _action_context(session_id: str, client_timezone: str | None = None):
    """Give deterministic UI actions the same safe logging context as messages."""
    timezone_token = set_display_timezone(client_timezone)
    session_token = active_session_id.set(session_id)
    tools_token = current_turn_tools.set([])
    turn_token = current_turn_id.set(new_turn_id())
    try:
        yield current_turn_id.get()
    finally:
        active_session_id.reset(session_token)
        current_turn_tools.reset(tools_token)
        current_turn_id.reset(turn_token)
        reset_display_timezone(timezone_token)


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
    """Append this turn using a trusted warm cache, with cold recovery.

    A warm process already owns the authoritative session mapping and has
    either hydrated this transcript or successfully persisted it.  Re-reading
    the JSONB column before every append adds a redundant network round trip.
    If the cache is absent (for example after a restart), hydrate it once from
    Supabase, then continue using the same safe single-writer path.
    """
    cache_key = _transcript_cache_key(db_pk)
    lock = _transcript_lock(db_pk)
    with lock:
        current = _transcript_cache.get(cache_key)
        if current is None:
            with db_query_context(
                stage="transcript_hydration",
                blocking_first_audio=False,
                result_needed_by_next_stage=False,
                critical_path=False,
            ):
                res = (
                    _supabase.table("conversation_sessions")
                    .select("transcript_json")
                    .eq("session_id", db_pk)
                    .execute()
                )
            if not res.data:
                return
            current = sanitize_log_payload(
                res.data[0].get("transcript_json") or [],
                auth_stage=auth_stage,
            )

        # Work on a new list so a failed write never mutates the last known
        # durable cache.  The entries are redacted before they reach memory or
        # Supabase; verification values are never retained here.
        updated = list(current)
        ts = datetime.now(timezone.utc).isoformat()
        safe_user_text = redact_sensitive_user_text(user_text, auth_stage=auth_stage)
        user_entry = {"role": "user", "content": safe_user_text, "ts": ts}
        if safe_user_text == REDACTED_VERIFICATION_INPUT:
            user_entry["sensitive"] = True
        updated.append(user_entry)
        if tool_calls_summary:
            updated.append({
                "role": "tools",
                "calls": sanitize_log_payload(tool_calls_summary, auth_stage=auth_stage),
                "ts": ts,
            })
        updated.append({
            "role": "assistant",
            "content": redact_sensitive_user_text(reply_text, auth_stage=auth_stage),
            "ts": ts,
        })

        with db_query_context(
            stage="transcript_persist",
            blocking_first_audio=False,
            result_needed_by_next_stage=False,
            critical_path=False,
        ):
            _supabase.table("conversation_sessions").update(
                {"transcript_json": updated}
            ).eq("session_id", db_pk).execute()
        _transcript_cache[cache_key] = updated


def _persist_transcript_in_background(
    db_metrics: Any | None,
    *,
    session_id: str,
    turn_id: str,
    db_pk: int,
    user_text: str,
    reply_text: str,
    tool_calls_summary: list[dict],
    auth_stage: str | None,
) -> None:
    """Persist non-critical transcript data after a stream has been sent.

    FastAPI owns execution of the BackgroundTasks queue.  We bind the same
    request metrics object only for the deferred query trace; no unbounded
    thread or fire-and-forget task is created here.
    """
    db_token = bind_db_metrics(db_metrics) if db_metrics is not None else None
    started = time.perf_counter()
    try:
        _append_to_transcript(
            db_pk,
            user_text,
            reply_text,
            tool_calls_summary,
            auth_stage,
        )
        deferred_metrics = db_metrics.snapshot() if db_metrics is not None else {}
        log_latency_event(
            "transcript_persist_deferred",
            session_id=session_id,
            turn_id=turn_id,
            duration_ms=(time.perf_counter() - started) * 1000.0,
            status="success",
            path="stream",
            db_query_count=deferred_metrics.get("db_query_count", 0),
            db_total_ms=deferred_metrics.get("db_total_ms", 0.0),
            db_queries=deferred_metrics.get("db_queries", []),
            noncritical_db_ms=deferred_metrics.get("noncritical_db_ms", 0.0),
        )
    except Exception:
        log.exception("Deferred transcript persistence failed")
        deferred_metrics = db_metrics.snapshot() if db_metrics is not None else {}
        log_latency_event(
            "transcript_persist_deferred",
            session_id=session_id,
            turn_id=turn_id,
            duration_ms=(time.perf_counter() - started) * 1000.0,
            status="error",
            path="stream",
            db_query_count=deferred_metrics.get("db_query_count", 0),
            db_total_ms=deferred_metrics.get("db_total_ms", 0.0),
            db_queries=deferred_metrics.get("db_queries", []),
            noncritical_db_ms=deferred_metrics.get("noncritical_db_ms", 0.0),
        )
    finally:
        if db_token is not None:
            stop_db_metrics(db_token)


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
    on_event: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[str, list[dict], dict, RagResult | None]:
    """Retrieve evidence and make one final generation call for RAG routes.

    The optional callback is used only by ``/agent/stream``. Retrieval and
    structured-tool work still complete before generation, while generation
    itself forwards each model text chunk immediately.
    """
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
                # The profile came from the server-bound authenticated member
                # id.  Reuse its plan identity for the RAG resolver without
                # trusting any request or model-supplied plan id.
                _remember_authenticated_plan_context(
                    session_id,
                    {**profile, "authenticated": True},
                )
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
            authenticated_plan_resolver=_cached_authenticated_plan_context,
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
    retrieval_timings = dict(rag_result.timings_ms) if rag_result else {}
    rag_stage_timing = {
        "plan_session_resolution_ms": float(
            retrieval_timings.get("plan_session_resolution_ms", 0.0)
        ),
        "member_resolution_ms": float(
            retrieval_timings.get("member_resolution_ms", 0.0)
        ),
        "plan_resolution_ms": float(
            retrieval_timings.get("plan_resolution_ms", 0.0)
        ),
        "embedding_ms": float(retrieval_timings.get("embedding_ms", 0.0)),
        "retrieval_ms": float(
            retrieval_timings.get(
                "retrieval_ms",
                retrieval_timings.get("search_ms", 0.0),
            )
        ),
        "postprocess_ms": float(retrieval_timings.get("postprocess_ms", 0.0)),
        "RAG_total_ms": total_rag_ms,
        "rag_ms": total_rag_ms,
    }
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
                **rag_stage_timing,
                "embedding_cache_hit": bool(
                    rag_result and rag_result.timings_ms.get("embedding_cache_hit", 0.0)
                ),
                "LLM_TTFT": 0.0,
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
                    "LLM_TTFT": 0.0,
                    "rag_ms": total_rag_ms,
                    "RAG_total_ms": total_rag_ms,
                    **{
                        key: value
                        for key, value in rag_stage_timing.items()
                        if key not in {"rag_ms", "RAG_total_ms"}
                    },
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
        generation_kwargs = (
            {"on_event": on_event} if on_event is not None else {}
        )
        reply_text, generation_timing = generate_evidence_response(
            text,
            evidence.prompt_for(text),
            **generation_kwargs,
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
            **rag_stage_timing,
            "embedding_cache_hit": bool(
                rag_result and rag_result.timings_ms.get("embedding_cache_hit", 0.0)
            ),
            "LLM_TTFT": float(generation_timing.get("ttft_ms", 0.0)),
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
            "LLM_TTFT": float(generation_timing.get("ttft_ms", 0.0)),
            **{
                key: value
                for key, value in rag_stage_timing.items()
                if key not in {"rag_ms", "RAG_total_ms"}
            },
            "RAG_total_ms": total_rag_ms,
        },
        rag_result,
    )


def _message_text(message: Any, skip_tool_calls: bool = False) -> str:
    """Extract only spoken text from an AI message or message chunk."""
    if isinstance(message, ToolMessage):
        return ""
    message_type = str(getattr(message, "type", "")).lower()
    if not isinstance(message, AIMessage) and message_type not in {
        "ai",
        "aimessage",
        "aimessagechunk",
    }:
        return ""
    if skip_tool_calls and (
        getattr(message, "tool_calls", None)
        or getattr(message, "tool_call_chunks", None)
    ):
        return ""
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        block_type = str(content.get("type", "")).lower()
        if "tool" in block_type or block_type in {"reasoning", "thinking"}:
            return ""
        return str(content.get("text", content.get("content", "")) or "")
    if isinstance(content, list):
        text_parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                text_parts.append(block)
                continue
            if not isinstance(block, dict):
                continue
            block_type = str(block.get("type", "")).lower()
            if "tool" in block_type or block_type in {"reasoning", "thinking"}:
                continue
            if block.get("text") is not None:
                text_parts.append(str(block.get("text") or ""))
            elif block.get("content") is not None:
                text_parts.append(str(block.get("content") or ""))
        return "".join(text_parts)
    return str(content or "")


def _graph_stream_parts(item: Any):
    """Normalize LangGraph v1/v2 and legacy update-only stream records."""
    if isinstance(item, dict) and item.get("type") in {"messages", "updates"}:
        yield item["type"], item.get("data")
        return
    if isinstance(item, tuple) and len(item) == 2 and item[0] in {
        "messages",
        "updates",
    }:
        yield item[0], item[1]
        return
    yield "updates", item


def _notify_stream_event(
    on_event: Callable[[dict[str, Any]], None] | None,
    event: dict[str, Any],
) -> None:
    if on_event is not None:
        on_event(event)


def _run_agent_turn(
    text: str,
    session_id: str,
    procedure_code: str | None = None,
    on_event: Callable[[dict[str, Any]], None] | None = None,
) -> tuple[str, list[dict], dict]:
    """Run one LangGraph turn, optionally forwarding real model chunks.

    ``stream_mode="messages"`` carries provider-generated AIMessageChunk
    objects.  ``updates`` is consumed alongside it only for completed node
    state, especially parsed tool calls and ToolMessages.  The return value
    still contains the complete response for transcripts, logs, and guards.
    """
    member_id = _session_member_id.get(session_id)
    if member_id is None:
        # The structured workflow state is authoritative. Keep the legacy
        # graph cache synchronized even after a process-local state hydrate.
        session_state = get_session_state(session_id)
        if session_state.authenticated and session_state.member_id is not None:
            member_id = session_state.member_id
            _session_member_id[session_id] = member_id
    config = get_config(
        session_id,
        member_id=member_id,
        procedure_code=procedure_code,
    )
    # P1.1: Select graph based on auth state — pre-auth gets 1 tool, post-auth
    # gets the full tool set.
    active_graph = get_graph(is_authenticated=member_id is not None)
    reply_parts: list[str] = []
    tool_results: list[dict] = []
    pending_calls: dict[str, dict] = {}
    announced_tool_calls: set[str] = set()

    model_started = time.perf_counter()
    log_latency_event(
        "model_request_start",
        session_id=session_id,
        path="langgraph_agent",
    )
    first_model_token_at: float | None = None
    first_model_text_delta_at: float | None = None
    t_llm_start: float | None = None
    t_llm_end: float | None = None
    t_tool_total: float = 0.0

    def note_model_token(output_type: str) -> None:
        nonlocal first_model_token_at, t_llm_start, t_llm_end
        now = time.perf_counter()
        if first_model_token_at is None:
            first_model_token_at = now
            elapsed_ms = (now - model_started) * 1000.0
            log_latency_event(
                "first_model_token",
                session_id=session_id,
                ttft_ms=elapsed_ms,
                first_model_token_ms=elapsed_ms,
                path="langgraph_agent",
                output_type=output_type,
            )
        if t_llm_start is None:
            t_llm_start = now
        t_llm_end = now

    def emit_text_delta(chunk_text: str) -> None:
        nonlocal first_model_text_delta_at
        if not chunk_text:
            return
        reply_parts.append(chunk_text)
        now = time.perf_counter()
        if first_model_text_delta_at is None:
            first_model_text_delta_at = now
            if on_event is not None:
                log_latency_event(
                    "first_model_text_delta",
                    session_id=session_id,
                    first_model_text_delta_ms=(now - model_started) * 1000.0,
                    path="langgraph_agent",
                )
        _notify_stream_event(
            on_event,
            {
                "type": "model_text_delta",
                "text": chunk_text,
                "model_elapsed_ms": (now - model_started) * 1000.0,
            },
        )

    def remember_tool_calls(message: Any) -> None:
        for index, tool_call in enumerate(getattr(message, "tool_calls", []) or []):
            tool_name = str(tool_call.get("name") or "unknown_tool")
            call_id = str(
                tool_call.get("id")
                or f"{tool_name}:{index}:{len(pending_calls)}"
            )
            pending_calls[call_id] = {
                "tool": tool_name,
                "args": tool_call.get("args", {}) or {},
            }
            if call_id not in announced_tool_calls:
                announced_tool_calls.add(call_id)
                _notify_stream_event(
                    on_event,
                    {"type": "tool_start", "tool": tool_name},
                )

    member_context_token = active_member_id.set(
        int(member_id) if member_id is not None else None
    )
    try:
        graph_stream = active_graph.stream(
            {"messages": [HumanMessage(content=text)]},
            config=config,
            stream_mode=["messages", "updates"],
            version="v1",
        )
        for item in graph_stream:
            for stream_type, stream_data in _graph_stream_parts(item):
                if stream_type == "messages":
                    if not isinstance(stream_data, tuple) or len(stream_data) != 2:
                        continue
                    message_chunk, _message_metadata = stream_data
                    chunk_has_tool_call = bool(
                        getattr(message_chunk, "tool_calls", None)
                        or getattr(message_chunk, "tool_call_chunks", None)
                    )
                    chunk_text = _message_text(
                        message_chunk,
                        skip_tool_calls=True,
                    )
                    if chunk_text or chunk_has_tool_call:
                        note_model_token(
                            "tool_call" if chunk_has_tool_call and not chunk_text else "text"
                        )
                    if chunk_text:
                        emit_text_delta(chunk_text)
                    continue

                if not isinstance(stream_data, dict):
                    continue
                for node_name, node_output in stream_data.items():
                    if not isinstance(node_output, dict):
                        continue
                    msgs = node_output.get("messages", []) or []
                    if not isinstance(msgs, list):
                        msgs = [msgs]

                    if node_name == "tools":
                        t_tool_node_start = time.perf_counter()
                        for msg in msgs:
                            if not isinstance(msg, ToolMessage):
                                continue
                            try:
                                result_data = json.loads(msg.content)
                            except (json.JSONDecodeError, TypeError):
                                result_data = msg.content

                            if msg.name == "find_innetwork_providers":
                                _remember_provider_options(session_id, result_data)

                            call_meta = pending_calls.pop(msg.tool_call_id, {})
                            if msg.tool_call_id not in announced_tool_calls:
                                announced_tool_calls.add(msg.tool_call_id)
                                _notify_stream_event(
                                    on_event,
                                    {"type": "tool_start", "tool": msg.name},
                                )
                            tool_results.append({
                                "tool": msg.name,
                                "args": call_meta.get("args", {}),
                                "result": result_data,
                            })
                            _notify_stream_event(
                                on_event,
                                {"type": "tool_end", "tool": msg.name, "status": "success"},
                            )

                            # If authentication succeeded, record member_id for subsequent turns.
                            if msg.name == "authenticate_member" and isinstance(result_data, dict):
                                if result_data.get("authenticated") and result_data.get("member_id"):
                                    try:
                                        _session_member_id[session_id] = int(result_data["member_id"])
                                    except (ValueError, TypeError):
                                        pass
                                    _remember_authenticated_plan_context(
                                        session_id,
                                        result_data,
                                    )

                            # Stage the first live slot when the member has
                            # explicitly asked for the earliest/first one.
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
                                    pass

                            log.info("Tool %s returned %d chars", msg.name, len(str(result_data)))
                        t_tool_total += (time.perf_counter() - t_tool_node_start) * 1000.0

                    elif node_name == "agent":
                        for msg in msgs:
                            if not isinstance(msg, AIMessage):
                                continue
                            tool_calls = getattr(msg, "tool_calls", []) or []
                            if tool_calls:
                                note_model_token("tool_call")
                                remember_tool_calls(msg)
                                continue
                            full_text = _message_text(msg)
                            if full_text:
                                note_model_token("text")
                                emitted_text = "".join(reply_parts)
                                if full_text != emitted_text:
                                    delta = (
                                        full_text[len(emitted_text):]
                                        if full_text.startswith(emitted_text)
                                        else full_text
                                    )
                                    emit_text_delta(delta)

    except Exception as exc:
        model_error_ms = (time.perf_counter() - model_started) * 1000.0
        log_latency_event(
            "model_complete",
            session_id=session_id,
            duration_ms=model_error_ms,
            model_complete_ms=model_error_ms,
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
    finally:
        active_member_id.reset(member_context_token)

    reply_text = "".join(reply_parts)
    # Clean stray markdown formatting and non-standard punctuation for the
    # spoken transcript while preserving the complete accumulated response.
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

    model_ms = round((time.perf_counter() - model_started) * 1000.0, 2)
    llm_ms = (
        round((t_llm_end - t_llm_start) * 1000.0, 2)
        if t_llm_start is not None and t_llm_end is not None
        else model_ms
    )
    first_model_token_ms = round(
        (first_model_token_at - model_started) * 1000.0
        if first_model_token_at is not None
        else model_ms,
        2,
    )
    first_model_text_delta_ms = round(
        (first_model_text_delta_at - model_started) * 1000.0
        if first_model_text_delta_at is not None
        else 0.0,
        2,
    )
    log_latency_event(
        "model_complete",
        session_id=session_id,
        duration_ms=model_ms,
        model_complete_ms=model_ms,
        status="success",
        path="langgraph_agent",
    )
    return reply_text, tool_results, {
        "llm_ms": llm_ms,
        "ttft_ms": first_model_token_ms,
        "tool_ms": round(t_tool_total, 2),
        "first_model_token_ms": first_model_token_ms,
        "first_model_text_delta_ms": first_model_text_delta_ms,
        "model_complete_ms": model_ms,
    }


def _supports_stream_callback(func: Callable[..., Any]) -> bool:
    """Return whether a turn runner accepts the streaming event callback."""
    try:
        parameters = inspect.signature(func).parameters.values()
    except (TypeError, ValueError):
        return True
    return any(parameter.name == "on_event" for parameter in parameters)


def _sse_event(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, default=str)}\n\n"


def _client_eos_elapsed_ms(
    body: MessageRequest,
    now_epoch_ms: float | None = None,
) -> float | None:
    """Approximate elapsed time from client EOS to a backend milestone.

    The browser and API normally share the workstation clock.  Clamp clock
    skew to zero so a small timestamp mismatch cannot produce a negative
    latency.  The client also reports its own on-play value separately.
    """
    if body.client_eos_at_ms is None:
        return None
    current_ms = now_epoch_ms if now_epoch_ms is not None else time.time() * 1000.0
    return round(max(0.0, current_ms - float(body.client_eos_at_ms)), 2)


class _StreamingPhraseBuffer:
    """Turn model deltas into natural, low-latency Google TTS phrases.

    The model and timer callback can both produce phrases, so this class is
    lock-protected.  A sentence boundary is preferred, a comma/semicolon/
    colon is accepted once the minimum word count is reached, and the maximum
    word/latency limits guarantee progress for long or paused generations.
    Every split is made at a character boundary already present in the model
    text; no text is synthesized, discarded, or reordered.
    """

    _WORD = re.compile(r"\b[\w']+\b")
    _SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])(?:\s+|$)")
    _NATURAL_BOUNDARY = re.compile(r"(?<=[,;:])(?:\s+|$)")

    def __init__(
        self,
        *,
        config: Any | None = None,
        on_timer_flush: Callable[[list[str]], None] | None = None,
    ) -> None:
        phrase_config = config or get_tts_phrase_config()
        self.min_words = int(phrase_config.min_words)
        self.max_words = max(self.min_words, int(phrase_config.max_words))
        self.max_phrase_ms = float(phrase_config.max_phrase_ms)
        self._on_timer_flush = on_timer_flush
        self._buffer = ""
        self._buffer_started_at: float | None = None
        self._timer: Timer | None = None
        self._closed = False
        self._lock = RLock()

    @classmethod
    def _word_count(cls, text: str) -> int:
        return len(cls._WORD.findall(text))

    def _cancel_timer_locked(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None

    def _arm_timer_locked(self) -> None:
        if self._timer is not None or not self._buffer or self._closed:
            return
        timer = Timer(self.max_phrase_ms / 1000.0, self._flush_on_timer)
        timer.daemon = True
        self._timer = timer
        timer.start()

    def _take_locked(self, split_at: int) -> str:
        split_at = max(1, min(len(self._buffer), split_at))
        phrase = self._buffer[:split_at]
        self._buffer = self._buffer[split_at:]
        return phrase

    def _split_at_max_words_locked(self) -> int:
        matches = list(self._WORD.finditer(self._buffer))
        if len(matches) < self.max_words:
            return len(self._buffer)
        target_end = matches[self.max_words - 1].end()
        trailing = re.search(r"\s+", self._buffer[target_end:])
        if trailing is not None:
            return target_end + trailing.end()
        return target_end

    def _drain_ready_locked(self) -> list[str]:
        phrases: list[str] = []
        while self._buffer:
            sentence = self._SENTENCE_BOUNDARY.search(self._buffer)
            if sentence is not None:
                candidate = self._buffer[: sentence.end()]
                candidate_words = self._word_count(candidate)
                # A terminating sentence is already a natural speech unit;
                # do not hold short but complete responses behind the word
                # threshold.  The minimum applies to non-sentence
                # punctuation and timer-free fragments.
                if 1 <= candidate_words <= self.max_words:
                    phrases.append(self._take_locked(sentence.end()))
                    continue

            natural = self._NATURAL_BOUNDARY.search(self._buffer)
            if natural is not None:
                candidate = self._buffer[: natural.end()]
                candidate_words = self._word_count(candidate)
                if self.min_words <= candidate_words <= self.max_words:
                    phrases.append(self._take_locked(natural.end()))
                    continue

            if self._word_count(self._buffer) >= self.max_words:
                phrases.append(self._take_locked(self._split_at_max_words_locked()))
                continue
            break
        return [phrase for phrase in phrases if phrase.strip()]

    def _flush_on_timer(self) -> None:
        with self._lock:
            self._timer = None
            if self._closed or not self._buffer:
                return
            # The latency threshold is an explicit permission to send the
            # current natural fragment even when it has fewer than min_words.
            phrases = [self._take_locked(len(self._buffer))]
            if self._buffer:
                self._buffer_started_at = time.perf_counter()
                self._arm_timer_locked()
            else:
                self._buffer_started_at = None
            # Deliver while holding the re-entrant lock.  This closes the
            # small race where model completion could enqueue the sentinel
            # between the timer taking its phrase and invoking the callback.
            if phrases and self._on_timer_flush is not None:
                try:
                    self._on_timer_flush([phrase for phrase in phrases if phrase.strip()])
                except Exception:
                    log.exception("TTS phrase timer callback failed")

    def push(self, text: str) -> list[str]:
        if not text:
            return []
        with self._lock:
            if self._closed:
                return []
            if not self._buffer:
                self._buffer_started_at = time.perf_counter()
            self._buffer += text
            phrases = self._drain_ready_locked()
            if phrases:
                self._cancel_timer_locked()
                if self._buffer:
                    self._buffer_started_at = time.perf_counter()
            if self._buffer:
                self._arm_timer_locked()
            else:
                self._buffer_started_at = None
                self._cancel_timer_locked()
            return phrases

    def flush(self) -> list[str]:
        with self._lock:
            self._cancel_timer_locked()
            phrase = self._buffer
            self._buffer = ""
            self._buffer_started_at = None
            return [phrase] if phrase.strip() else []

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._cancel_timer_locked()


_TTS_TEXT_SENTINEL = object()


def _run_in_client_timezone(
    client_timezone: str | None,
    callback: Callable[..., Any],
    *args: Any,
    **kwargs: Any,
) -> Any:
    """Run one non-streaming operation with client-local display formatting."""
    timezone_token = set_display_timezone(client_timezone)
    try:
        return callback(*args, **kwargs)
    finally:
        reset_display_timezone(timezone_token)


def _stream_model_route_response(
    *,
    body: MessageRequest,
    request_started: float,
    stream_turn_id: str,
    db_pk: int,
    routing_state: AgentSessionState,
    decision: IntentDecision,
    pre_turn_results: list[dict],
    procedure_code: str | None,
    routing_ms: float,
    db_ms: float,
    rag_route: Any | None = None,
    db_metrics: Any | None = None,
    background_tasks: BackgroundTasks | None = None,
) -> StreamingResponse:
    """Create an SSE response whose worker forwards model chunks immediately."""
    rag_used = rag_route is not None

    def turn_runner(on_event: Callable[[dict[str, Any]], None]):
        if rag_used:
            return _run_direct_rag_turn(
                body.text,
                body.session_id,
                rag_route,
                procedure_code=procedure_code,
                on_event=on_event,
            )
        return _run_agent_turn(
            body.text,
            body.session_id,
            procedure_code=procedure_code,
            on_event=on_event,
        )

    def event_generator():
        nonlocal decision
        stream_started = time.perf_counter()
        log_latency_event(
            "response_stream_start",
            session_id=body.session_id,
            turn_id=stream_turn_id,
            duration_ms=(stream_started - request_started) * 1000.0,
            status="success",
            path="stream",
        )
        if rag_used:
            yield _sse_event({"type": "status", "status": "checking_plan"})
        yield _sse_event({"type": "status", "status": "model_generating"})

        event_queue: Queue[tuple[str, Any]] = Queue()
        worker_tools: list[dict] = []
        streaming_tts_enabled = get_tts_mode() == "streaming"
        tts_text_queue: Queue[Any] | None = (
            Queue() if streaming_tts_enabled else None
        )
        tts_cancel_event = Event()
        tts_input_closed = Event()
        tts_phrase_config = get_tts_phrase_config()
        first_speakable_phrase_at: float | None = None
        phrase_count = 0
        model_delta_seen = Event()
        tts_thread: Thread | None = None
        tts_metrics: dict[str, Any] = {}
        model_request_started_at: float | None = None

        def queue_tts_phrases(phrases: list[str]) -> None:
            nonlocal first_speakable_phrase_at, phrase_count
            if tts_text_queue is None or tts_cancel_event.is_set():
                return
            for phrase in phrases:
                if not str(phrase).strip() or tts_cancel_event.is_set():
                    continue
                phrase_count += 1
                if first_speakable_phrase_at is None:
                    first_speakable_phrase_at = time.perf_counter()
                    first_speakable_ms = (
                        first_speakable_phrase_at - request_started
                    ) * 1000.0
                    log_latency_event(
                        "first_speakable_phrase",
                        session_id=body.session_id,
                        turn_id=stream_turn_id,
                        duration_ms=first_speakable_ms,
                        status="success",
                        path="stream",
                        word_count=len(re.findall(r"\b[\w']+\b", str(phrase))),
                    )
                tts_text_queue.put(str(phrase))

        tts_phrase_buffer = _StreamingPhraseBuffer(
            config=tts_phrase_config,
            on_timer_flush=queue_tts_phrases,
        )

        def close_tts_input() -> None:
            if not streaming_tts_enabled or tts_text_queue is None:
                return
            if not tts_input_closed.is_set():
                tts_input_closed.set()
                tts_text_queue.put(_TTS_TEXT_SENTINEL)

        def tts_text_iterator():
            if tts_text_queue is None:
                return
            while True:
                text_item = tts_text_queue.get()
                if text_item is _TTS_TEXT_SENTINEL:
                    return
                if tts_cancel_event.is_set():
                    return
                if str(text_item).strip():
                    yield str(text_item)

        def _reply_from_turn_result(turn_result: Any) -> str:
            if isinstance(turn_result, tuple) and turn_result:
                return str(turn_result[0] or "")
            return ""

        def tts_worker() -> None:
            nonlocal tts_metrics
            stream_handle: Any | None = None
            first_audio_chunk_created_ms: float | None = None
            first_audio_chunk_created_at_ms: int | None = None
            try:
                event_queue.put((
                    "event",
                    {
                        "type": "status",
                        "status": "tts_streaming",
                        "turn_id": stream_turn_id,
                        "audio_transport": "sse_base64",
                        "audio_encoding": get_streaming_audio_encoding(),
                        "audio_mime_type": get_streaming_audio_mime_type(),
                    },
                ))
                streaming_tts = get_google_streaming_tts()
                stream_handle = streaming_tts.stream(
                    tts_text_iterator(),
                    cancel_event=tts_cancel_event,
                    timeline_started_at=request_started,
                )
                for chunk_index, audio_chunk in enumerate(stream_handle):
                    if tts_cancel_event.is_set():
                        break
                    if not audio_chunk:
                        continue
                    if first_audio_chunk_created_ms is None:
                        first_audio_chunk_created_ms = round(
                            (time.perf_counter() - request_started) * 1000.0,
                            2,
                        )
                        first_audio_chunk_created_at_ms = int(time.time() * 1000)
                        log_latency_event(
                            "first_audio_chunk_created",
                            session_id=body.session_id,
                            turn_id=stream_turn_id,
                            duration_ms=first_audio_chunk_created_ms,
                            status="success",
                            path="stream",
                        )
                    event_queue.put((
                        "event",
                        {
                            "type": "audio_chunk",
                            "turn_id": stream_turn_id,
                            "audio_content": base64.b64encode(audio_chunk).decode("ascii"),
                            "audio_encoding": get_streaming_audio_encoding(),
                            "audio_mime_type": get_streaming_audio_mime_type(),
                            "chunk_index": chunk_index,
                            "server_audio_created_ms": first_audio_chunk_created_ms,
                            "server_audio_created_at_ms": first_audio_chunk_created_at_ms,
                        },
                    ))
                metrics = getattr(stream_handle, "metrics", None)
                if hasattr(metrics, "as_dict"):
                    tts_metrics = metrics.as_dict()
                elif isinstance(metrics, dict):
                    tts_metrics = dict(metrics)
                if first_audio_chunk_created_ms is not None:
                    tts_metrics["first_audio_chunk_created_ms"] = (
                        first_audio_chunk_created_ms
                    )
                    tts_metrics["server_audio_created_at_ms"] = (
                        first_audio_chunk_created_at_ms
                    )
                if tts_metrics.get("first_tts_text_sent_ms", 0.0):
                    log_latency_event(
                        "phrase_sent_to_google",
                        session_id=body.session_id,
                        turn_id=stream_turn_id,
                        duration_ms=float(tts_metrics["first_tts_text_sent_ms"]),
                        status="success",
                        path="stream",
                    )
            except GoogleStreamingTTSError as exc:
                log.warning("Google streaming TTS unavailable: %s", exc)
                event_queue.put((
                    "event",
                    {
                        "type": "tts_error",
                        "message": "Google Cloud TTS streaming is unavailable.",
                    },
                ))
                metrics = getattr(stream_handle, "metrics", None)
                if hasattr(metrics, "as_dict"):
                    tts_metrics = metrics.as_dict()
                tts_metrics.setdefault("error", str(exc))
            except Exception as exc:
                log.exception("Google streaming TTS failed")
                event_queue.put((
                    "event",
                    {
                        "type": "tts_error",
                        "message": "Google Cloud TTS streaming failed.",
                    },
                ))
                metrics = getattr(stream_handle, "metrics", None)
                if hasattr(metrics, "as_dict"):
                    tts_metrics = metrics.as_dict()
                tts_metrics.setdefault("error", str(exc))
            finally:
                if stream_handle is not None:
                    close = getattr(stream_handle, "close", None)
                    if callable(close):
                        close()
                event_queue.put(("tts_done", dict(tts_metrics)))

        def receive_event(event: dict[str, Any]) -> None:
            if event.get("type") == "model_text_delta":
                model_delta_seen.set()
            event_queue.put(("event", event))
            if (
                streaming_tts_enabled
                and tts_text_queue is not None
                and event.get("type") == "model_text_delta"
            ):
                queue_tts_phrases(
                    tts_phrase_buffer.push(str(event.get("text") or ""))
                )

        def worker() -> None:
            nonlocal model_request_started_at
            db_token = bind_db_metrics(db_metrics) if db_metrics is not None else None
            timezone_token = set_display_timezone(body.client_timezone)
            session_token = active_session_id.set(body.session_id)
            tools_token = current_turn_tools.set(worker_tools)
            turn_token = current_turn_id.set(stream_turn_id)
            try:
                model_request_started_at = time.perf_counter()
                turn_result = turn_runner(receive_event)
                if streaming_tts_enabled and tts_text_queue is not None:
                    # Compatibility runners may not expose model deltas. Feed
                    # their completed response to TTS only in that fallback;
                    # real LangGraph/model streams are sent incrementally.
                    if not model_delta_seen.is_set():
                        fallback_text = _reply_from_turn_result(turn_result)
                        if fallback_text:
                            queue_tts_phrases(tts_phrase_buffer.push(fallback_text))
                    queue_tts_phrases(tts_phrase_buffer.flush())
                    tts_phrase_buffer.close()
                    close_tts_input()
                event_queue.put(("result", turn_result))
            except BaseException as exc:  # propagate through the SSE boundary
                tts_phrase_buffer.close()
                close_tts_input()
                event_queue.put(("error", exc))
            finally:
                if db_token is not None:
                    stop_db_metrics(db_token)
                active_session_id.reset(session_token)
                current_turn_tools.reset(tools_token)
                current_turn_id.reset(turn_token)
                reset_display_timezone(timezone_token)

        worker_thread = Thread(
            target=worker,
            name=f"uhc-agent-stream-{stream_turn_id}",
            daemon=True,
        )
        if streaming_tts_enabled:
            tts_thread = Thread(
                target=tts_worker,
                name=f"uhc-tts-stream-{stream_turn_id}",
                daemon=True,
            )
            tts_thread.start()
        worker_thread.start()

        first_text_ms: float | None = None
        emitted_model_delta = False
        turn_result: Any = None
        stream_error: BaseException | None = None
        result_received = False
        tts_finished = not streaming_tts_enabled
        first_audio_delivered_ms: float | None = None
        eos_to_first_audio_ms: float | None = None
        try:
            while not (result_received and tts_finished):
                try:
                    kind, value = event_queue.get(timeout=0.5)
                except Empty:
                    if (
                        result_received
                        and (tts_thread is None or not tts_thread.is_alive())
                    ):
                        tts_finished = True
                    continue
                if kind == "event":
                    event = dict(value)
                    event_type = event.get("type")
                    if event_type == "model_text_delta":
                        text_delta = str(event.get("text") or "")
                        if not text_delta:
                            continue
                        emitted_model_delta = True
                        if first_text_ms is None:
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
                                source="model_text_delta",
                            )
                        # Internal timing fields stay in analytics/metadata;
                        # clients receive only safe event data.
                        client_event = {
                            key: event[key]
                            for key in ("type", "text")
                            if key in event
                        }
                        yield _sse_event(client_event)
                        # Preserve the established stream event for clients
                        # that already consume text_delta.
                        yield _sse_event({"type": "text_delta", "text": text_delta})
                    elif event_type == "audio_chunk":
                        # Audio is base64 encoded per chunk only because SSE is
                        # a text transport; the backend never builds a full
                        # audio file before yielding these events.
                        if first_audio_delivered_ms is None:
                            first_audio_delivered_ms = round(
                                (time.perf_counter() - request_started) * 1000.0,
                                2,
                            )
                            eos_to_first_audio_ms = _client_eos_elapsed_ms(body)
                            log_latency_event(
                                "first_audio_delivered",
                                session_id=body.session_id,
                                turn_id=stream_turn_id,
                                duration_ms=first_audio_delivered_ms,
                                status="success",
                                path="stream",
                                eos_to_first_audio_ms=eos_to_first_audio_ms,
                            )
                        yield _sse_event(event)
                    elif event_type == "tts_error":
                        yield _sse_event(event)
                    elif event_type in {"tool_start", "tool_end"}:
                        # Tool arguments/results are intentionally not exposed
                        # on the speech event; only lifecycle metadata travels.
                        yield _sse_event({
                            key: event[key]
                            for key in ("type", "tool", "status")
                            if key in event
                        })
                    elif event_type == "status":
                        yield _sse_event(event)
                    continue
                if kind == "error":
                    stream_error = value
                    result_received = True
                    continue
                if kind == "result":
                    turn_result = value
                    result_received = True
                    continue
                if kind == "tts_done":
                    tts_metrics = dict(value or {})
                    tts_finished = True
        finally:
            # Closing an SSE response (for example after barge-in) stops new
            # text inputs and asks both the model and Google RPC to finish.
            tts_cancel_event.set()
            tts_phrase_buffer.close()
            close_tts_input()
            worker_thread.join(timeout=0.5)
            if tts_thread is not None:
                tts_thread.join(timeout=0.5)

        if stream_error is not None:
            log_latency_event(
                "response_complete",
                session_id=body.session_id,
                turn_id=stream_turn_id,
                duration_ms=(time.perf_counter() - request_started) * 1000.0,
                status="error",
                path="stream",
                rag_used=rag_used,
            )
            yield _sse_event({
                "type": "error",
                "message": "The agent could not complete this response.",
            })
            yield "data: [DONE]\n\n"
            return

        if rag_used:
            reply_text, turn_tool_results, turn_timing, rag_result = turn_result
        else:
            reply_text, turn_tool_results, turn_timing = turn_result
            rag_result = None

        # Compatibility for provider wrappers that expose invoke() but do not
        # produce text chunks. Production LangGraph uses messages mode above;
        # this fallback still preserves the old event contract.
        if not emitted_model_delta and reply_text:
            fallback_text = str(reply_text)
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
                source="model_fallback",
            )
            yield _sse_event({"type": "model_text_delta", "text": fallback_text})
            yield _sse_event({"type": "text_delta", "text": fallback_text})

        reply_text = _run_in_client_timezone(
            body.client_timezone,
            normalize_datetime_text,
            str(reply_text or ""),
        )
        provider_options_for_response: list[dict[str, Any]] = []
        if not rag_used and routing_state.authenticated:
            turn_tool_results = [
                item
                for item in turn_tool_results
                if item.get("tool") != "authenticate_member"
            ]
            reply_text = _guard_post_auth_reply(
                reply_text,
                body.text,
                body.session_id,
            )

        if not rag_used:
            provider_options_from_turn = _provider_options_from_results(turn_tool_results)
            same_turn_provider = resolve_provider_choice(
                body.text,
                provider_options_from_turn,
            )
            if same_turn_provider is not None:
                provider, slots, _updated = _run_in_client_timezone(
                    body.client_timezone,
                    _select_provider_and_slots,
                    body.session_id,
                    db_pk,
                    routing_state,
                    int(same_turn_provider["provider_id"]),
                )
                reply_text = (
                    f"I selected {provider['name']}. Choose an available appointment time."
                )
                turn_tool_results = [
                    item
                    for item in turn_tool_results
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
                    "slot_search",
                    1.0,
                    reason="explicit provider choice",
                )
            else:
                provider_options_for_response = _provider_choice_required(
                    routing_state,
                    turn_tool_results,
                )
            if provider_options_for_response:
                reply_text = _provider_selection_prompt(provider_options_for_response)
                decision = IntentDecision(
                    "provider_search",
                    1.0,
                    reason="provider choice required",
                )

        tool_results = pre_turn_results + turn_tool_results
        if first_text_ms is None:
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
                source="completed_response",
            )

        sources = _rag_sources(rag_result) if rag_result is not None else []
        for source in sources:
            yield _sse_event({"type": "source", "source": source})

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
        db_token = bind_db_metrics(db_metrics) if db_metrics is not None else None
        try:
            state = _sync_state_after_turn(
                db_pk,
                routing_state,
                decision,
                body.text,
                tool_results,
            )

            # Transcript data is useful for recovery and audit, but it is not
            # needed to produce the current answer or the first audio chunk.
            # FastAPI executes this bounded background task after the SSE body
            # has been delivered.  Direct unit callers without a route-owned
            # BackgroundTasks object retain the synchronous compatibility path.
            tools_called_summary = [
                {"tool": item.get("tool"), "args": item.get("args", {})}
                for item in tool_results
            ]
            if background_tasks is not None:
                background_tasks.add_task(
                    _persist_transcript_in_background,
                    db_metrics,
                    session_id=body.session_id,
                    turn_id=stream_turn_id,
                    db_pk=db_pk,
                    user_text=body.text,
                    reply_text=reply_text,
                    tool_calls_summary=tools_called_summary,
                    auth_stage=state.auth_stage,
                )
            else:
                try:
                    _append_to_transcript(
                        db_pk,
                        body.text,
                        reply_text,
                        tools_called_summary,
                        auth_stage=state.auth_stage,
                    )
                except Exception:
                    log.exception("Failed to persist streamed transcript")
        finally:
            if db_token is not None:
                stop_db_metrics(db_token)

        model_start_offset_ms = (
            (model_request_started_at - request_started) * 1000.0
            if model_request_started_at is not None
            else 0.0
        )
        model_metric_values = {
            "first_model_token_ms": float(
                turn_timing.get(
                    "first_model_token_ms",
                    turn_timing.get("ttft_ms", 0.0),
                )
            ),
            "first_model_text_delta_ms": float(
                turn_timing.get("first_model_text_delta_ms", 0.0)
            ),
            "model_complete_ms": float(
                turn_timing.get(
                    "model_complete_ms",
                    turn_timing.get("llm_ms", 0.0),
                )
            ),
        }
        model_timing_from_request = {
            key: round(
                model_start_offset_ms
                + model_metric_values[key],
                2,
            )
            for key in (
                "first_model_token_ms",
                "first_model_text_delta_ms",
                "model_complete_ms",
            )
        }
        stream_timing = {
            "db_ms": round(float(db_ms), 2),
            "routing_ms": round(float(routing_ms), 2),
            "routing_start_ms": round(float(db_ms), 2),
            "routing_end_ms": round(float(db_ms + routing_ms), 2),
            "model_request_start_ms": round(
                model_start_offset_ms,
                2,
            )
            if model_request_started_at is not None
            else None,
            "first_model_token_from_request_ms": model_timing_from_request[
                "first_model_token_ms"
            ],
            "first_model_text_delta_from_request_ms": model_timing_from_request[
                "first_model_text_delta_ms"
            ],
            "model_complete_from_request_ms": model_timing_from_request[
                "model_complete_ms"
            ],
            "llm_ms": round(float(turn_timing.get("llm_ms", 0.0)), 2),
            "tool_ms": round(float(turn_timing.get("tool_ms", 0.0)), 2),
            "ttft_ms": round(float(turn_timing.get("ttft_ms", 0.0)), 2),
            "first_model_token_ms": round(
                float(turn_timing.get("first_model_token_ms", turn_timing.get("ttft_ms", 0.0))),
                2,
            ),
            "first_model_text_delta_ms": round(
                float(turn_timing.get("first_model_text_delta_ms", 0.0)),
                2,
            ),
            "model_complete_ms": round(
                float(turn_timing.get("model_complete_ms", turn_timing.get("llm_ms", 0.0))),
                2,
            ),
            "first_text_ms": first_text_ms,
            "first_speakable_phrase_ms": round(
                (first_speakable_phrase_at - request_started) * 1000.0,
                2,
            )
            if first_speakable_phrase_at is not None
            else None,
            "first_audio_delivered_ms": first_audio_delivered_ms,
            "eos_to_first_audio_ms": eos_to_first_audio_ms,
            "tts_phrase_count": phrase_count,
            "tts_min_words": tts_phrase_config.min_words,
            "tts_max_words": tts_phrase_config.max_words,
            "tts_max_phrase_ms": tts_phrase_config.max_phrase_ms,
            "total_backend_ms": round(
                (time.perf_counter() - request_started) * 1000.0,
                2,
            ),
            **{
                key: round(float(turn_timing[key]), 2)
                for key in (
                    "rag_ms",
                    "RAG_total_ms",
                    "plan_session_resolution_ms",
                    "member_resolution_ms",
                    "plan_resolution_ms",
                    "embedding_ms",
                    "retrieval_ms",
                    "postprocess_ms",
                    "LLM_TTFT",
                )
                if key in turn_timing
            },
            **{
                key: tts_metrics[key]
                for key in (
                    "tts_stream_open_ms",
                    "first_tts_text_sent_ms",
                    "google_tts_first_audio_ms",
                    "first_audio_chunk_created_ms",
                    "server_audio_created_at_ms",
                    "tts_total_ms",
                    "audio_chunk_count",
                    "audio_bytes",
                    "external_api_calls",
                    "cache_hit",
                    "cacheable",
                )
                if key in tts_metrics
            },
        }
        db_timing = (
            db_metrics.snapshot()
            if db_metrics is not None
            else db_metrics_snapshot()
        )
        stream_timing.update(db_timing)
        stream_timing["db_ms"] = db_timing["db_total_ms"]
        if "first_tts_text_sent_ms" in tts_metrics:
            stream_timing["phrase_sent_to_google_ms"] = tts_metrics[
                "first_tts_text_sent_ms"
            ]
        if "google_tts_first_audio_ms" in tts_metrics:
            stream_timing["first_TTS_audio_ms"] = tts_metrics[
                "google_tts_first_audio_ms"
            ]
        metadata = {
            "turn_id": stream_turn_id,
            "intent": decision.intent,
            "reply_text": reply_text,
            "session_state": _public_session_state(state),
            "ui_actions": _ui_actions_for(state),
            "safety_flags": [],
            "rag_used": rag_used,
            "sources": sources,
            "timing": stream_timing,
        }
        if rag_used and not sources:
            yield _sse_event({"type": "status", "status": "plan_check_complete"})
        if structured_data:
            yield _sse_event({"type": "structured_data", "data": structured_data})
        yield _sse_event({"type": "metadata", **metadata})
        # Preserve the legacy full-response token event for existing clients.
        yield _sse_event({"type": "token", "content": reply_text})
        yield _sse_event({"type": "done", **metadata})
        yield "data: [DONE]\n\n"
        log_latency_event(
            "response_complete",
            session_id=body.session_id,
            turn_id=stream_turn_id,
            duration_ms=(time.perf_counter() - request_started) * 1000.0,
            status="success",
            path="stream",
            rag_used=rag_used,
            first_text_ms=first_text_ms,
            model_complete_ms=stream_timing["model_complete_ms"],
            db_query_count=stream_timing["db_query_count"],
            db_total_ms=stream_timing["db_total_ms"],
            supabase_call_count=stream_timing.get(
                "supabase_call_count", stream_timing["db_query_count"]
            ),
            supabase_total_ms=stream_timing.get(
                "supabase_total_ms", stream_timing["db_total_ms"]
            ),
            db_queries=stream_timing["db_queries"],
            required_db_before_retrieval_ms=stream_timing.get(
                "required_db_before_retrieval_ms", 0.0
            ),
            retrieval_rpc_ms=stream_timing.get("retrieval_rpc_ms", 0.0),
            required_db_after_retrieval_ms=stream_timing.get(
                "required_db_after_retrieval_ms", 0.0
            ),
            noncritical_db_ms=stream_timing.get("noncritical_db_ms", 0.0),
            state_persist_ms=stream_timing.get("state_persist_ms", 0.0),
            supabase_critical_path_ms=stream_timing.get(
                "supabase_critical_path_ms", 0.0
            ),
            state_write_skipped=stream_timing.get("state_write_skipped"),
            state_dirty_fields=stream_timing.get("state_dirty_fields", []),
            **{
                key: stream_timing[key]
                for key in (
                    "plan_session_resolution_ms",
                    "member_resolution_ms",
                    "plan_resolution_ms",
                    "embedding_ms",
                    "retrieval_ms",
                    "postprocess_ms",
                    "RAG_total_ms",
                    "LLM_TTFT",
                    "first_TTS_audio_ms",
                )
                if key in stream_timing
            },
        )

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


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
            authenticated_plan_resolver=_cached_authenticated_plan_context,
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
        "request_to_first_audio_chunk_received_ms",
        "eos_to_first_audio_chunk_received_ms",
        "request_to_playback_start_ms",
        "eos_to_playback_start_ms",
        "client_first_audio_startup_ms",
        "server_audio_to_speaker_ms",
        "network_first_audio_ms",
        "decode_first_chunk_ms",
        "buffer_wait_before_play_ms",
        "audio_context_resume_ms",
        "scheduling_wait_ms",
    }
)

_AUDIO_TRACE_FIELDS = frozenset(
    {
        "trace_version",
        "audio_start_buffer_ms",
        "audio_transport",
        "audio_mime_type",
        "audio_context_state",
        "t_server_first_audio_created",
        "t_server_first_audio_created_ms",
        "t_client_first_audio_chunk_received",
        "t_client_first_audio_chunk_received_wall_ms",
        "t_audio_chunk_decode_start",
        "t_audio_chunk_decode_end",
        "t_audio_buffer_append_start",
        "t_audio_buffer_append_end",
        "t_audio_buffer_enqueued",
        "t_audio_context_resume_start",
        "t_audio_context_resume_end",
        "t_first_audio_scheduled",
        "t_first_audio_scheduled_wall_ms",
        "t_first_audio_playback_started",
        "t_first_audio_playback_started_wall_ms",
        "t_second_audio_chunk_received",
        "t_stream_done",
        "trace_generated_at_wall_ms",
        "network_first_audio_ms",
        "decode_first_chunk_ms",
        "buffer_wait_before_play_ms",
        "audio_context_resume_ms",
        "client_audio_startup_ms",
        "server_audio_to_speaker_ms",
        "scheduling_wait_ms",
        "audio_chunk_count",
        "audio_bytes",
        "audio_underrun_count",
        "audio_underrun_total_ms",
        "barge_in_to_audio_stop_ms",
        "minimum_queue_depth_ms",
        "average_queue_depth_ms",
        "maximum_queue_depth_ms",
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


@app.post("/agent/analytics/audio-trace")
def client_audio_trace(body: ClientAudioTraceRequest):
    """Store browser playback stages without speech text or healthcare content."""
    sanitized: dict[str, Any] = {}
    for key, value in body.trace.items():
        if key not in _AUDIO_TRACE_FIELDS:
            continue
        if value is None:
            sanitized[key] = None
        elif isinstance(value, bool):
            continue
        elif isinstance(value, (int, float)) and math.isfinite(float(value)):
            sanitized[key] = round(float(value), 3)
        elif isinstance(value, str) and key in {"audio_transport", "audio_mime_type", "audio_context_state"}:
            sanitized[key] = value[:120]
    log_latency_event(
        "client_audio_trace",
        session_id=body.session_id,
        turn_id=body.turn_id,
        input_mode=body.input_mode,
        **sanitized,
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
        "plan_session_resolution": latency_distribution([]),
        "member_resolution": latency_distribution([]),
        "plan_resolution": latency_distribution([]),
        "embedding": latency_distribution([]),
        "retrieval": latency_distribution([]),
        "postprocess": latency_distribution([]),
        "llm_ttft": latency_distribution([]),
        "first_tts_audio": latency_distribution([]),
        "eos_to_first_text": latency_distribution([]),
        "eos_to_first_audio": latency_distribution([]),
        "request_to_first_audio_chunk_received": latency_distribution([]),
        "eos_to_first_audio_chunk_received": latency_distribution([]),
        "request_to_playback_start": latency_distribution([]),
        "eos_to_playback_start": latency_distribution([]),
        "client_first_audio_startup": latency_distribution([]),
        "server_audio_to_speaker": latency_distribution([]),
        "network_first_audio": latency_distribution([]),
        "decode_first_chunk": latency_distribution([]),
        "buffer_wait_before_play": latency_distribution([]),
        "audio_context_resume": latency_distribution([]),
        "scheduling_wait": latency_distribution([]),
        "audio_underrun_count": latency_distribution([]),
        "audio_underrun_total_ms": latency_distribution([]),
        "minimum_queue_depth": latency_distribution([]),
        "average_queue_depth": latency_distribution([]),
        "maximum_queue_depth": latency_distribution([]),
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
    plan_session_resolution_values: list[float] = []
    member_resolution_values: list[float] = []
    plan_resolution_values: list[float] = []
    embedding_values: list[float] = []
    retrieval_values: list[float] = []
    postprocess_values: list[float] = []
    llm_ttft_values: list[float] = []
    first_tts_audio_values: list[float] = []
    cache_observations: list[bool] = []
    eos_to_first_text_values: list[float] = []
    eos_to_first_audio_values: list[float] = []
    request_to_first_audio_chunk_received_values: list[float] = []
    eos_to_first_audio_chunk_received_values: list[float] = []
    request_to_playback_start_values: list[float] = []
    eos_to_playback_start_values: list[float] = []
    client_first_audio_startup_values: list[float] = []
    server_audio_to_speaker_values: list[float] = []
    network_first_audio_values: list[float] = []
    decode_first_chunk_values: list[float] = []
    buffer_wait_before_play_values: list[float] = []
    audio_context_resume_values: list[float] = []
    scheduling_wait_values: list[float] = []
    audio_underrun_count_values: list[float] = []
    audio_underrun_total_ms_values: list[float] = []
    minimum_queue_depth_values: list[float] = []
    average_queue_depth_values: list[float] = []
    maximum_queue_depth_values: list[float] = []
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
                            (plan_session_resolution_values, "plan_session_resolution_ms"),
                            (member_resolution_values, "member_resolution_ms"),
                            (plan_resolution_values, "plan_resolution_ms"),
                            (embedding_values, "embedding_ms"),
                            (retrieval_values, "retrieval_ms"),
                            (postprocess_values, "postprocess_ms"),
                            (llm_ttft_values, "LLM_TTFT"),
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
                    elif event_type == "response_complete":
                        try:
                            first_tts_audio = float(record.get("first_TTS_audio_ms"))
                        except (TypeError, ValueError):
                            first_tts_audio = None
                        if first_tts_audio is not None and first_tts_audio >= 0:
                            first_tts_audio_values.append(first_tts_audio)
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
                        elif metric == "request_to_first_audio_chunk_received_ms":
                            request_to_first_audio_chunk_received_values.append(duration)
                        elif metric == "eos_to_first_audio_chunk_received_ms":
                            eos_to_first_audio_chunk_received_values.append(duration)
                        elif metric == "request_to_playback_start_ms":
                            request_to_playback_start_values.append(duration)
                        elif metric == "eos_to_playback_start_ms":
                            eos_to_playback_start_values.append(duration)
                        elif metric == "client_first_audio_startup_ms":
                            client_first_audio_startup_values.append(duration)
                        elif metric == "server_audio_to_speaker_ms":
                            server_audio_to_speaker_values.append(duration)
                        elif metric == "network_first_audio_ms":
                            network_first_audio_values.append(duration)
                        elif metric == "decode_first_chunk_ms":
                            decode_first_chunk_values.append(duration)
                        elif metric == "buffer_wait_before_play_ms":
                            buffer_wait_before_play_values.append(duration)
                        elif metric == "audio_context_resume_ms":
                            audio_context_resume_values.append(duration)
                        elif metric == "scheduling_wait_ms":
                            scheduling_wait_values.append(duration)
                    elif event_type == "client_audio_trace":
                        for target, key in (
                            (client_first_audio_startup_values, "client_audio_startup_ms"),
                            (server_audio_to_speaker_values, "server_audio_to_speaker_ms"),
                            (network_first_audio_values, "network_first_audio_ms"),
                            (decode_first_chunk_values, "decode_first_chunk_ms"),
                            (buffer_wait_before_play_values, "buffer_wait_before_play_ms"),
                            (audio_context_resume_values, "audio_context_resume_ms"),
                            (scheduling_wait_values, "scheduling_wait_ms"),
                            (audio_underrun_count_values, "audio_underrun_count"),
                            (audio_underrun_total_ms_values, "audio_underrun_total_ms"),
                            (minimum_queue_depth_values, "minimum_queue_depth_ms"),
                            (average_queue_depth_values, "average_queue_depth_ms"),
                            (maximum_queue_depth_values, "maximum_queue_depth_ms"),
                        ):
                            try:
                                value = float(record.get(key))
                            except (TypeError, ValueError):
                                continue
                            if value >= 0:
                                target.append(value)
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
        "plan_session_resolution": latency_distribution(
            plan_session_resolution_values
        ),
        "member_resolution": latency_distribution(member_resolution_values),
        "plan_resolution": latency_distribution(plan_resolution_values),
        "embedding": latency_distribution(embedding_values),
        "retrieval": latency_distribution(retrieval_values),
        "postprocess": latency_distribution(postprocess_values),
        "llm_ttft": latency_distribution(llm_ttft_values),
        "first_tts_audio": latency_distribution(first_tts_audio_values),
        "eos_to_first_text": latency_distribution(eos_to_first_text_values),
        "eos_to_first_audio": latency_distribution(eos_to_first_audio_values),
        "request_to_first_audio_chunk_received": latency_distribution(
            request_to_first_audio_chunk_received_values
        ),
        "eos_to_first_audio_chunk_received": latency_distribution(
            eos_to_first_audio_chunk_received_values
        ),
        "request_to_playback_start": latency_distribution(
            request_to_playback_start_values
        ),
        "eos_to_playback_start": latency_distribution(eos_to_playback_start_values),
        "client_first_audio_startup": latency_distribution(client_first_audio_startup_values),
        "server_audio_to_speaker": latency_distribution(server_audio_to_speaker_values),
        "network_first_audio": latency_distribution(network_first_audio_values),
        "decode_first_chunk": latency_distribution(decode_first_chunk_values),
        "buffer_wait_before_play": latency_distribution(buffer_wait_before_play_values),
        "audio_context_resume": latency_distribution(audio_context_resume_values),
        "scheduling_wait": latency_distribution(scheduling_wait_values),
        "audio_underrun_count": latency_distribution(audio_underrun_count_values),
        "audio_underrun_total_ms": latency_distribution(audio_underrun_total_ms_values),
        "minimum_queue_depth": latency_distribution(minimum_queue_depth_values),
        "average_queue_depth": latency_distribution(average_queue_depth_values),
        "maximum_queue_depth": latency_distribution(maximum_queue_depth_values),
    }

    return {
        "total_turns": len(turns),
        "total_tool_executions": len(tools),
        "avg_turn_duration_ms": round(avg_turn_ms, 2),
        "tools_breakdown": tool_stats,
        "latency": latency_summary,
        "recent_turns": turns[-10:],
    }


@app.post("/agent/tts", response_model=TtsResponse)
def agent_tts(body: TtsRequest):
    """Synthesize Google Cloud TTS without delaying the agent response.

    Fast paths and RAG responses intentionally return text before this network
    call completes. The frontend requests Google-generated audio immediately
    afterward when a streaming response is unavailable.
    """
    text = body.text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="text must not be empty")

    started = time.perf_counter()
    reset_last_tts_metrics()
    tts_bytes = synthesize_speech(text)
    tts_ms = round((time.perf_counter() - started) * 1000.0, 2)
    tts_metrics = get_last_tts_metrics()
    if not tts_metrics.get("recorded"):
        # Keep tests and alternate local adapters compatible with the legacy
        # bytes-only synthesize_speech contract.
        tts_metrics.update(
            {
                "tts_lookup_ms": 0.0,
                "tts_api_ms": tts_ms if tts_bytes else 0.0,
                "tts_ms": tts_ms,
                "external_api_calls": 1 if tts_bytes else 0,
            }
        )
    if not tts_bytes:
        log_latency_event(
            "tts_request_end",
            session_id=body.session_id,
            turn_id=body.turn_id,
            duration_ms=tts_ms,
            status="unavailable",
            path="tts",
            tts_lookup_ms=round(float(tts_metrics.get("tts_lookup_ms", 0.0)), 2),
            tts_api_ms=round(float(tts_metrics.get("tts_api_ms", 0.0)), 2),
            total_backend_ms=tts_ms,
            cache_hit=bool(tts_metrics.get("cache_hit", False)),
            cacheable=bool(tts_metrics.get("cacheable", False)),
            external_api_calls=int(tts_metrics.get("external_api_calls", 0)),
        )
        raise HTTPException(
            status_code=503,
            detail={
                "code": "TTS_UNAVAILABLE",
                "message": "Google Cloud TTS is unavailable.",
            },
        )

    log_latency_event(
        "tts_request_end",
        session_id=body.session_id,
        turn_id=body.turn_id,
        duration_ms=tts_ms,
        status="success",
        path="tts",
        tts_lookup_ms=round(float(tts_metrics.get("tts_lookup_ms", 0.0)), 2),
        tts_api_ms=round(float(tts_metrics.get("tts_api_ms", 0.0)), 2),
        total_backend_ms=tts_ms,
        cache_hit=bool(tts_metrics.get("cache_hit", False)),
        cacheable=bool(tts_metrics.get("cacheable", False)),
        external_api_calls=int(tts_metrics.get("external_api_calls", 0)),
    )
    return TtsResponse(
        audio_content=base64.b64encode(tts_bytes).decode("ascii"),
        timing={
            "tts_lookup_ms": round(float(tts_metrics.get("tts_lookup_ms", 0.0)), 2),
            "tts_api_ms": round(float(tts_metrics.get("tts_api_ms", 0.0)), 2),
            "tts_ms": tts_ms,
            "total_backend_ms": tts_ms,
        },
        cache_hit=bool(tts_metrics.get("cache_hit", False)),
        cacheable=bool(tts_metrics.get("cacheable", False)),
        external_api_calls=int(tts_metrics.get("external_api_calls", 0)),
    )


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
    db_metrics_token, _db_metrics = start_db_metrics()
    emergency = detect_emergency(body.text)
    t_timezone_token = set_display_timezone(body.client_timezone)
    t_sess_token  = active_session_id.set(body.session_id)
    t_tools_token = current_turn_tools.set([])
    turn_id       = new_turn_id()
    t_tid_token   = current_turn_id.set(turn_id)
    rag_used = False
    skip_cloud_tts = False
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
                timing={
                    "db_session_ms": 0.0,
                    "db_ms": 0.0,
                    **db_metrics_snapshot(),
                    "total_duration_ms": emergency_duration_ms,
                },
            )

        # Pure greetings do not require a session lookup, an LLM, or a
        # synchronous TTS call. The frontend requests Google Cloud TTS after
        # receiving this immediate response.
        if is_simple_greeting(body.text):
            return _fast_greeting_response(body, turn_id, request_started)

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
        faq_question = classify_insurance_question(
            body.text,
            last_concept=getattr(routing_state, "last_insurance_faq_concept", None),
        )
        rag_route = classify_rag_need(
            body.text,
            routing_state,
            current_intent=decision.intent,
        )
        routing_category = routing_category_for_intent(
            decision.intent,
            rag_used=rag_route.use_rag,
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
            routing_category=routing_category,
        )
        response_intent: str | None = decision.intent
        log_analytics_event(
            event_type="intent_classified",
            data={
                "session_id": body.session_id,
                "intent": decision.intent,
                "routing_category": routing_category,
            },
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
        direct_provider_search: dict[str, str] | None = None
        direct_verification_status = False
        direct_symptom_turn = False
        direct_first_slot = False
        provider_options_for_response: list[dict[str, Any]] = []
        faq_concept = (
            faq_question.concept
            if faq_question is not None
            and faq_question.intent in {GENERAL_INSURANCE_FAQ, MEMBER_BENEFITS}
            and not faq_question.comparison
            else None
        )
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

        if (
            routing_state.authenticated
            and not direct_handoff
            and not routing_state.provider_options
            and decision.intent == "provider_search"
        ):
            direct_provider_search = _resolve_provider_search_request(
                body.text, routing_state
            )
        direct_verification_status = (
            routing_state.authenticated
            and _is_verification_status_question(body.text)
        )
        direct_symptom_turn = (
            routing_state.authenticated
            and decision.intent == "symptom_routing"
        )
        direct_first_slot = (
            routing_state.authenticated
            and routing_state.current_step == "pick_time"
            and routing_state.selected_provider_id is not None
            and is_first_slot_selection_request(body.text)
        )
        direct_slot_selection = (
            routing_state.authenticated
            and routing_state.current_step == "pick_time"
            and routing_state.selected_provider_id is not None
            and _looks_like_slot_selection(body.text)
        )

        # P0 transaction guard: explicit confirmation is handled without an
        # LLM interpretation and calls the existing DB tool exactly once.
        if decision.intent == GENERAL_INSURANCE_FAQ:
            reply_text = answer_general_insurance_question(faq_question)
            tool_results = pre_turn_results
            turn_timing = {"llm_ms": 0.0, "ttft_ms": 0.0, "tool_ms": 0.0}
            agent_turn_ms = 0.0
            skip_cloud_tts = True
        elif decision.intent == MEMBER_BENEFITS:
            reply_text, member_tool_results, turn_timing = _run_member_insurance_turn(
                body.session_id,
                body.text,
                faq_question,
            )
            tool_results = pre_turn_results + member_tool_results
            agent_turn_ms = float(turn_timing.get("tool_ms", 0.0))
            skip_cloud_tts = True
        elif direct_provider_selection is not None:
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
            skip_cloud_tts = True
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
            skip_cloud_tts = True
        elif direct_provider_search is not None:
            t0_agent = time.perf_counter()
            specialty = direct_provider_search["specialty"]
            city = direct_provider_search["city"]
            providers = _find_innetwork_providers(specialty, city)
            tool_results = pre_turn_results + [{
                "tool": "find_innetwork_providers",
                "args": {"specialty": specialty, "city": city},
                "result": providers,
            }]
            provider_options_for_response = [dict(provider) for provider in providers]
            reply_text = (
                _provider_selection_prompt(provider_options_for_response)
                if provider_options_for_response
                else "I could not find an in-network provider for that specialty and location. Please try another location or ask for a representative."
            )
            turn_timing = {
                "llm_ms": 0.0,
                "ttft_ms": 0.0,
                "tool_ms": (time.perf_counter() - t0_agent) * 1000.0,
            }
            agent_turn_ms = (time.perf_counter() - t0_agent) * 1000.0
            response_intent = "provider_search"
            skip_cloud_tts = True
        elif direct_verification_status:
            reply_text = "Yes, your membership is verified. How can I help with your benefits?"
            tool_results = pre_turn_results
            turn_timing = {"llm_ms": 0.0, "ttft_ms": 0.0, "tool_ms": 0.0}
            agent_turn_ms = 0.0
            response_intent = "general_help"
            skip_cloud_tts = True
        elif direct_symptom_turn:
            reply_text, symptom_tool_results, turn_timing = _run_deterministic_symptom_turn(
                body.session_id,
                body.text,
            )
            tool_results = pre_turn_results + symptom_tool_results
            agent_turn_ms = float(turn_timing.get("tool_ms", 0.0))
            skip_cloud_tts = True
        elif direct_slot_selection:
            reply_text, slot_tool_results, turn_timing = _run_deterministic_slot_selection_turn(
                body.session_id,
                body.text,
                routing_state,
            )
            tool_results = pre_turn_results + slot_tool_results
            slot_selected = any(
                item.get("tool") == "book_appointment"
                for item in slot_tool_results
            )
            decision = IntentDecision(
                "booking_request" if slot_selected else "slot_search",
                1.0,
                reason=(
                    "explicit appointment time choice"
                    if slot_selected
                    else "appointment time did not match an offered slot"
                ),
            )
            response_intent = decision.intent
            agent_turn_ms = float(turn_timing.get("tool_ms", 0.0))
            skip_cloud_tts = True
        elif direct_first_slot:
            reply_text, slot_tool_results, turn_timing = _run_first_slot_selection_turn(
                body.session_id,
                routing_state,
            )
            tool_results = pre_turn_results + slot_tool_results
            agent_turn_ms = float(turn_timing.get("tool_ms", 0.0))
            response_intent = "booking_request"
            skip_cloud_tts = True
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
            skip_cloud_tts = True
        elif not routing_state.authenticated and decision.intent == "auth":
            reply_text, tool_results, routing_state, auth_tool_ms = _deterministic_auth_turn(
                body.session_id,
                body.text,
                routing_state,
            )
            turn_timing = {"llm_ms": 0.0, "ttft_ms": 0.0, "tool_ms": auth_tool_ms}
            agent_turn_ms = 0.0
            skip_cloud_tts = True
        elif (
            routing_state.authenticated
            and not rag_route.use_rag
            and decision.intent in {"coverage_check", "cost_estimate"}
            and procedure_code
        ):
            t0_agent = time.perf_counter()
            direct_reply, benefit_tool_results, turn_timing = _run_structured_benefit_turn(
                body.session_id,
                decision.intent,
                procedure_code,
            )
            reply_text = direct_reply
            tool_results = pre_turn_results + benefit_tool_results
            agent_turn_ms = (time.perf_counter() - t0_agent) * 1000.0
            skip_cloud_tts = True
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
            # Defer Google Cloud TTS to the frontend's /agent/tts request so
            # the RAG answer is not blocked by a second synchronous round trip.
            skip_cloud_tts = True
        elif direct_handoff:
            reply_text = (
                "I can connect you with a representative. This prototype does not "
                "transfer calls yet, but your conversation context is ready for handoff."
            )
            tool_results = pre_turn_results
            turn_timing = {"llm_ms": 0.0, "tool_ms": 0.0}
            agent_turn_ms = 0.0
            skip_cloud_tts = True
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
            skip_cloud_tts = True
        else:
            # 2. Run the agent turn. The wrapped booking tool can only return a
            # confirmation-required result until this branch is reached.
            t0_agent = time.perf_counter()
            reply_text, agent_tool_results, turn_timing = _run_agent_turn(
                body.text,
                body.session_id,
                procedure_code=procedure_code,
            )
            if routing_state.authenticated:
                agent_tool_results = [
                    item
                    for item in agent_tool_results
                    if item.get("tool") != "authenticate_member"
                ]
                reply_text = _guard_post_auth_reply(
                    reply_text,
                    body.text,
                    body.session_id,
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
            faq_concept=faq_concept,
        )

        # 3. Synthesize speech inline for model turns. Deterministic and RAG
        # paths set skip_cloud_tts and use /agent/tts from the frontend so
        # first text is not delayed by this network call.
        import base64 as _b64
        audio_content: str | None = None
        tts_ms = 0.0
        tts_lookup_ms = 0.0
        tts_api_ms = 0.0
        tts_cache_hit = False
        tts_cacheable = False
        tts_external_api_calls = 0
        effective_reply = reply_text or "(no reply generated)"
        if effective_reply.strip() and not skip_cloud_tts:
            t0_tts = time.perf_counter()
            reset_last_tts_metrics()
            log_latency_event(
                "tts_request_start",
                session_id=body.session_id,
                path="message",
            )
            tts_bytes = synthesize_speech(effective_reply)
            tts_ms = (time.perf_counter() - t0_tts) * 1000.0
            tts_metrics = get_last_tts_metrics()
            if not tts_metrics.get("recorded"):
                tts_metrics.update(
                    {
                        "tts_lookup_ms": 0.0,
                        "tts_api_ms": tts_ms if tts_bytes else 0.0,
                        "external_api_calls": 1 if tts_bytes else 0,
                    }
                )
            tts_lookup_ms = round(float(tts_metrics.get("tts_lookup_ms", 0.0)), 2)
            tts_api_ms = round(float(tts_metrics.get("tts_api_ms", 0.0)), 2)
            tts_cache_hit = bool(tts_metrics.get("cache_hit", False))
            tts_cacheable = bool(tts_metrics.get("cacheable", False))
            tts_external_api_calls = int(tts_metrics.get("external_api_calls", 0))
            log_latency_event(
                "tts_request_end",
                session_id=body.session_id,
                duration_ms=tts_ms,
                status="success" if tts_bytes else "unavailable",
                path="message",
                tts_lookup_ms=tts_lookup_ms,
                tts_api_ms=tts_api_ms,
                cache_hit=tts_cache_hit,
                cacheable=tts_cacheable,
                external_api_calls=tts_external_api_calls,
            )
            if tts_bytes:
                audio_content = _b64.b64encode(tts_bytes).decode("utf-8")
                log.info("Cloud TTS synthesized %d bytes in %.1fms", len(tts_bytes), tts_ms)
            else:
                log.info("Cloud TTS unavailable (%.1fms)", tts_ms)

        # 4. Pick best structured_data for frontend card rendering
        structured_data = (
            {"type": "find_innetwork_providers", "data": provider_options_for_response}
            if provider_options_for_response
            else _pick_structured_data(tool_results)
        )

        total_duration_ms = (time.perf_counter() - t_start) * 1000.0
        response_timing: dict[str, Any] = {
            "db_session_ms": round(db_session_ms, 2),
            "db_ms": round(db_session_ms, 2),
            "routing_ms": routing_ms,
            "agent_turn_ms": round(agent_turn_ms, 2),
            "llm_ms": round(float(turn_timing.get("llm_ms", 0.0)), 2),
            "ttft_ms": round(float(turn_timing.get("ttft_ms", 0.0)), 2),
            "tool_ms": round(float(turn_timing.get("tool_ms", 0.0)), 2),
            "first_text_ms": first_text_ms,
            "tts_ms": round(tts_ms, 2),
            "tts_lookup_ms": tts_lookup_ms,
            "tts_api_ms": tts_api_ms,
            "total_duration_ms": round(total_duration_ms, 2),
            "total_backend_ms": round(total_duration_ms, 2),
        }
        db_timing = db_metrics_snapshot()
        response_timing.update(db_timing)
        response_timing["db_ms"] = db_timing["db_total_ms"]
        for timing_key in (
            "rag_ms",
            "RAG_total_ms",
            "plan_session_resolution_ms",
            "member_resolution_ms",
            "plan_resolution_ms",
            "embedding_ms",
            "retrieval_ms",
            "postprocess_ms",
            "LLM_TTFT",
            "first_TTS_audio_ms",
        ):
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

        # 4. Offload transcript persistence to FastAPI's bounded background
        # task queue.  It is not needed for the current answer, but the same
        # request-scoped metrics object keeps the deferred DB operation
        # observable without putting it back on the voice-critical path.
        background_tasks.add_task(
            _persist_transcript_in_background,
            _db_metrics,
            session_id=body.session_id,
            turn_id=turn_id,
            db_pk=db_pk,
            user_text=body.text,
            reply_text=reply_text,
            tool_calls_summary=tools_called_summary,
            auth_stage=auth_stage,
        )

        # Log turn level performance metrics to analytics.jsonl
        log_analytics_event(
            event_type="agent_turn",
            data={
                "session_id": body.session_id,
                "db_pk": db_pk,
                "intent": response_intent,
                "routing_category": routing_category_for_intent(
                    response_intent or decision.intent,
                    rag_used=rag_used,
                ),
                "conversation_step": state.current_step,
                "user_text_len": len(body.text),
                "reply_text_len": len(reply_text),
                "tools_called": [t["tool"] for t in tool_results],
                "tool_count": len(tool_results),
                "db_session_ms": round(db_session_ms, 2),
                "db_ms": db_timing["db_total_ms"],
                **db_timing,
                "agent_turn_ms": round(agent_turn_ms, 2),
                "routing_ms": routing_ms,
                "llm_ms":        turn_timing["llm_ms"],
                "ttft_ms":       turn_timing.get("ttft_ms", 0.0),
                "tool_ms":       turn_timing["tool_ms"],
                "first_text_ms": first_text_ms,
                "tts_ms":         round(tts_ms, 2),
                "tts_lookup_ms": round(tts_lookup_ms, 2),
                "tts_api_ms": round(tts_api_ms, 2),
                "tts_cache_hit": tts_cache_hit,
                "tts_cacheable": tts_cacheable,
                "tts_external_api_calls": tts_external_api_calls,
                "total_duration_ms": round(total_duration_ms, 2),
                "total_backend_ms": round(total_duration_ms, 2),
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
        # Deferred paths are synthesized by the frontend through /agent/tts.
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
            tts_lookup_ms=tts_lookup_ms,
            tts_api_ms=tts_api_ms,
            tts_cache_hit=tts_cache_hit,
            tts_external_api_calls=tts_external_api_calls,
            **db_timing,
            **{
                key: response_timing[key]
                for key in (
                    "plan_session_resolution_ms",
                    "member_resolution_ms",
                    "plan_resolution_ms",
                    "embedding_ms",
                    "retrieval_ms",
                    "postprocess_ms",
                    "RAG_total_ms",
                    "LLM_TTFT",
                    "first_TTS_audio_ms",
                )
                if key in response_timing
            },
        )

        return MessageResponse(**response_kwargs)
    finally:
        stop_db_metrics(db_metrics_token)
        reset_display_timezone(t_timezone_token)
        active_session_id.reset(t_sess_token)
        current_turn_tools.reset(t_tools_token)
        current_turn_id.reset(t_tid_token)


@app.post("/agent/stream")
def agent_stream(body: MessageRequest, background_tasks: BackgroundTasks):
    """
    Stream agent response tokens real-time over Server-Sent Events (SSE).
    Enables instant Text-To-Speech (TTS) audio playback on the frontend.
    """
    if not body.text.strip():
        raise HTTPException(status_code=422, detail="text must not be empty")

    request_started = time.perf_counter()
    db_metrics_token, _db_metrics = start_db_metrics()
    emergency = detect_emergency(body.text)
    t_timezone_token = set_display_timezone(body.client_timezone)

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
    db_ms = 0.0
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
                "turn_id": stream_turn_id,
                "intent": "emergency",
                "reply_text": reply_text,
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
                **db_metrics_snapshot(),
            }
        elif is_simple_greeting(body.text):
            fast_response = _fast_greeting_response(
                body,
                stream_turn_id,
                request_started,
                path="stream",
            )
            reply_text = fast_response.reply_text
            structured_data = None
            first_text_ms = float(fast_response.timing.get("first_text_ms", 0.0))
            stream_turn_timing = dict(fast_response.timing)
            routing_ms = float(fast_response.timing.get("routing_ms", 0.0))
            db_timing = db_metrics_snapshot()
            metadata = {
                "turn_id": stream_turn_id,
                "intent": fast_response.intent,
                "reply_text": reply_text,
                "session_state": fast_response.session_state,
                "ui_actions": fast_response.ui_actions,
                "safety_flags": [],
                "rag_used": False,
                "sources": [],
                "timing": {
                    "db_ms": 0.0,
                    **db_timing,
                    "routing_ms": routing_ms,
                    "llm_ms": 0.0,
                    "tool_ms": 0.0,
                    "ttft_ms": 0.0,
                    "first_text_ms": first_text_ms,
                    "tts_lookup_ms": 0.0,
                    "tts_api_ms": 0.0,
                    "total_backend_ms": first_text_ms,
                },
            }
        else:
            # Keep stream session setup consistent with /agent/message.
            db_started = time.perf_counter()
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
            db_ms = round((time.perf_counter() - db_started) * 1000.0, 2)
            routing_started = time.perf_counter()
            log_latency_event(
                "routing_start",
                session_id=body.session_id,
                turn_id=stream_turn_id,
                path="stream",
            )
            decision = route_intent(body.text, routing_state)
            faq_question = classify_insurance_question(
                body.text,
                last_concept=getattr(routing_state, "last_insurance_faq_concept", None),
            )
            rag_route = classify_rag_need(
                body.text,
                routing_state,
                current_intent=decision.intent,
            )
            routing_category = routing_category_for_intent(
                decision.intent,
                rag_used=rag_route.use_rag,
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
                routing_category=routing_category,
            )
            log_analytics_event(
                event_type="intent_classified",
                data={
                    "session_id": body.session_id,
                    "intent": decision.intent,
                    "routing_category": routing_category,
                },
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
            direct_provider_search: dict[str, str] | None = None
            direct_verification_status = False
            direct_symptom_turn = False
            direct_first_slot = False
            provider_options_for_response: list[dict[str, Any]] = []
            faq_concept = (
                faq_question.concept
                if faq_question is not None
                and faq_question.intent in {GENERAL_INSURANCE_FAQ, MEMBER_BENEFITS}
                and not faq_question.comparison
                else None
            )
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

            if (
                routing_state.authenticated
                and not direct_handoff
                and not routing_state.provider_options
                and decision.intent == "provider_search"
            ):
                direct_provider_search = _resolve_provider_search_request(
                    body.text, routing_state
                )
            direct_verification_status = (
                routing_state.authenticated
                and _is_verification_status_question(body.text)
            )
            direct_symptom_turn = (
                routing_state.authenticated
                and decision.intent == "symptom_routing"
            )
            direct_first_slot = (
                routing_state.authenticated
                and routing_state.current_step == "pick_time"
                and routing_state.selected_provider_id is not None
                and is_first_slot_selection_request(body.text)
            )
            direct_slot_selection = (
                routing_state.authenticated
                and routing_state.current_step == "pick_time"
                and routing_state.selected_provider_id is not None
                and _looks_like_slot_selection(body.text)
            )

            if decision.intent == GENERAL_INSURANCE_FAQ:
                reply_text = answer_general_insurance_question(faq_question)
                tool_results = pre_turn_results
                stream_turn_timing = {"llm_ms": 0.0, "ttft_ms": 0.0, "tool_ms": 0.0}
            elif decision.intent == MEMBER_BENEFITS:
                reply_text, member_tool_results, stream_turn_timing = _run_member_insurance_turn(
                    body.session_id,
                    body.text,
                    faq_question,
                )
                tool_results = pre_turn_results + member_tool_results
            elif direct_provider_selection is not None:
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
            elif direct_provider_search is not None:
                t0_provider = time.perf_counter()
                specialty = direct_provider_search["specialty"]
                city = direct_provider_search["city"]
                providers = _find_innetwork_providers(specialty, city)
                tool_results = pre_turn_results + [{
                    "tool": "find_innetwork_providers",
                    "args": {"specialty": specialty, "city": city},
                    "result": providers,
                }]
                provider_options_for_response = [dict(provider) for provider in providers]
                reply_text = (
                    _provider_selection_prompt(provider_options_for_response)
                    if provider_options_for_response
                    else "I could not find an in-network provider for that specialty and location. Please try another location or ask for a representative."
                )
                stream_turn_timing = {
                    "llm_ms": 0.0,
                    "ttft_ms": 0.0,
                    "tool_ms": (time.perf_counter() - t0_provider) * 1000.0,
                }
                decision = IntentDecision(
                    "provider_search", 1.0, reason="explicit provider search"
                )
            elif direct_verification_status:
                reply_text = "Yes, your membership is verified. How can I help with your benefits?"
                tool_results = pre_turn_results
                stream_turn_timing = {"llm_ms": 0.0, "ttft_ms": 0.0, "tool_ms": 0.0}
                decision = IntentDecision(
                    "general_help", 1.0, reason="verification status"
                )
            elif direct_symptom_turn:
                reply_text, symptom_tool_results, stream_turn_timing = _run_deterministic_symptom_turn(
                    body.session_id,
                    body.text,
                )
                tool_results = pre_turn_results + symptom_tool_results
            elif direct_slot_selection:
                reply_text, slot_tool_results, stream_turn_timing = _run_deterministic_slot_selection_turn(
                    body.session_id,
                    body.text,
                    routing_state,
                )
                tool_results = pre_turn_results + slot_tool_results
                slot_selected = any(
                    item.get("tool") == "book_appointment"
                    for item in slot_tool_results
                )
                decision = IntentDecision(
                    "booking_request" if slot_selected else "slot_search",
                    1.0,
                    reason=(
                        "explicit appointment time choice"
                        if slot_selected
                        else "appointment time did not match an offered slot"
                    ),
                )
            elif direct_first_slot:
                reply_text, slot_tool_results, stream_turn_timing = _run_first_slot_selection_turn(
                    body.session_id,
                    routing_state,
                )
                tool_results = pre_turn_results + slot_tool_results
                decision = IntentDecision(
                    "booking_request", 1.0, reason="first available slot request"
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
            elif not routing_state.authenticated and decision.intent == "auth":
                reply_text, tool_results, routing_state, auth_tool_ms = _deterministic_auth_turn(
                    body.session_id,
                    body.text,
                    routing_state,
                )
                stream_turn_timing = {
                    "llm_ms": 0.0,
                    "ttft_ms": 0.0,
                    "tool_ms": auth_tool_ms,
                }
            elif (
                routing_state.authenticated
                and not rag_route.use_rag
                and decision.intent in {"coverage_check", "cost_estimate"}
                and procedure_code
            ):
                direct_reply, benefit_tool_results, stream_turn_timing = _run_structured_benefit_turn(
                    body.session_id,
                    decision.intent,
                    procedure_code,
                )
                reply_text = direct_reply
                tool_results = pre_turn_results + benefit_tool_results
            elif rag_route.use_rag:
                return _stream_model_route_response(
                    body=body,
                    request_started=request_started,
                    stream_turn_id=stream_turn_id,
                    db_pk=db_pk,
                    routing_state=routing_state,
                    decision=decision,
                    pre_turn_results=pre_turn_results,
                    procedure_code=procedure_code,
                    routing_ms=routing_ms,
                    db_ms=db_ms,
                    rag_route=rag_route,
                    db_metrics=_db_metrics,
                    background_tasks=background_tasks,
                )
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
                if _supports_stream_callback(_run_agent_turn):
                    return _stream_model_route_response(
                        body=body,
                        request_started=request_started,
                        stream_turn_id=stream_turn_id,
                        db_pk=db_pk,
                        routing_state=routing_state,
                        decision=decision,
                        pre_turn_results=pre_turn_results,
                        procedure_code=procedure_code,
                        routing_ms=routing_ms,
                        db_ms=db_ms,
                        db_metrics=_db_metrics,
                        background_tasks=background_tasks,
                    )
                # _run_agent_turn returns (reply, tools, timing); the timing
                # value was previously omitted here and caused tuple-unpack
                # failures for every stream request.
                reply_text, agent_tool_results, stream_turn_timing = _run_agent_turn(
                    body.text,
                    body.session_id,
                    procedure_code=procedure_code,
                )
                if routing_state.authenticated:
                    agent_tool_results = [
                        item
                        for item in agent_tool_results
                        if item.get("tool") != "authenticate_member"
                    ]
                    reply_text = _guard_post_auth_reply(
                        reply_text,
                        body.text,
                        body.session_id,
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
                faq_concept=faq_concept,
            )
            metadata = {
                "turn_id": stream_turn_id,
                "intent": decision.intent,
                "reply_text": reply_text,
                "session_state": _public_session_state(state),
                "ui_actions": _ui_actions_for(state),
                "safety_flags": [],
                "rag_used": rag_used,
                "sources": sources,
                "timing": {
                    "routing_ms": routing_ms,
                    "ttft_ms": round(float(stream_turn_timing.get("ttft_ms", 0.0)), 2),
                    "first_text_ms": first_text_ms,
                    **db_metrics_snapshot(),
            **{
                key: round(float(stream_turn_timing[key]), 2)
                        for key in (
                            "rag_ms",
                            "RAG_total_ms",
                            "plan_session_resolution_ms",
                            "member_resolution_ms",
                            "plan_resolution_ms",
                            "embedding_ms",
                            "retrieval_ms",
                            "postprocess_ms",
                            "LLM_TTFT",
                        )
                        if key in stream_turn_timing
                    },
                },
            }
    finally:
        stop_db_metrics(db_metrics_token)
        reset_display_timezone(t_timezone_token)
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
        tts_cancel_event = Event()
        stream_handle: Any | None = None
        first_audio_delivered_ms: float | None = None
        eos_to_first_audio_ms: float | None = None
        first_audio_chunk_created_ms: float | None = None
        first_audio_chunk_created_at_ms: int | None = None
        try:
            yield from events
            tts_metrics: dict[str, Any] = {}
            if get_tts_mode() == "streaming":
                yield _sse_event({
                    "type": "status",
                    "status": "tts_streaming",
                    "turn_id": stream_turn_id,
                    "audio_transport": "sse_base64",
                    "audio_encoding": get_streaming_audio_encoding(),
                    "audio_mime_type": get_streaming_audio_mime_type(),
                })
                try:
                    stream_handle = get_google_streaming_tts().stream_text(
                        reply_text,
                        cancel_event=tts_cancel_event,
                        timeline_started_at=request_started,
                    )
                    for chunk_index, audio_chunk in enumerate(stream_handle):
                        if tts_cancel_event.is_set():
                            break
                        if not audio_chunk:
                            continue
                        if first_audio_chunk_created_ms is None:
                            first_audio_chunk_created_ms = round(
                                (time.perf_counter() - request_started) * 1000.0,
                                2,
                            )
                            first_audio_chunk_created_at_ms = int(time.time() * 1000)
                            log_latency_event(
                                "first_audio_chunk_created",
                                session_id=body.session_id,
                                turn_id=stream_turn_id,
                                duration_ms=first_audio_chunk_created_ms,
                                status="success",
                                path="stream",
                            )
                        if first_audio_delivered_ms is None:
                            first_audio_delivered_ms = round(
                                (time.perf_counter() - request_started) * 1000.0,
                                2,
                            )
                            eos_to_first_audio_ms = _client_eos_elapsed_ms(body)
                            log_latency_event(
                                "first_audio_delivered",
                                session_id=body.session_id,
                                turn_id=stream_turn_id,
                                duration_ms=first_audio_delivered_ms,
                                status="success",
                                path="stream",
                                eos_to_first_audio_ms=eos_to_first_audio_ms,
                            )
                        yield _sse_event({
                            "type": "audio_chunk",
                            "turn_id": stream_turn_id,
                            "audio_content": base64.b64encode(audio_chunk).decode("ascii"),
                            "audio_encoding": get_streaming_audio_encoding(),
                            "audio_mime_type": get_streaming_audio_mime_type(),
                            "chunk_index": chunk_index,
                            "server_audio_created_ms": first_audio_chunk_created_ms,
                            "server_audio_created_at_ms": first_audio_chunk_created_at_ms,
                        })
                    metrics = getattr(stream_handle, "metrics", None)
                    if hasattr(metrics, "as_dict"):
                        tts_metrics = metrics.as_dict()
                    elif isinstance(metrics, dict):
                        tts_metrics = dict(metrics)
                    if first_audio_chunk_created_ms is not None:
                        tts_metrics["first_audio_chunk_created_ms"] = (
                            first_audio_chunk_created_ms
                        )
                        tts_metrics["server_audio_created_at_ms"] = (
                            first_audio_chunk_created_at_ms
                        )
                except GoogleStreamingTTSError as exc:
                    log.warning("Google streaming TTS unavailable: %s", exc)
                    yield _sse_event({
                        "type": "tts_error",
                        "message": "Google Cloud TTS streaming is unavailable.",
                    })
                    metrics = getattr(stream_handle, "metrics", None)
                    if hasattr(metrics, "as_dict"):
                        tts_metrics = metrics.as_dict()
                    tts_metrics.setdefault("error", str(exc))
                except Exception as exc:
                    log.exception("Deterministic Google streaming TTS failed")
                    yield _sse_event({
                        "type": "tts_error",
                        "message": "Google Cloud TTS streaming failed.",
                    })
                    metrics = getattr(stream_handle, "metrics", None)
                    if hasattr(metrics, "as_dict"):
                        tts_metrics = metrics.as_dict()
                    tts_metrics.setdefault("error", str(exc))

            timing = dict(metadata.get("timing") or {})
            timing.update({
                key: tts_metrics[key]
                for key in (
                    "tts_stream_open_ms",
                    "first_tts_text_sent_ms",
                    "google_tts_first_audio_ms",
                    "first_audio_chunk_created_ms",
                    "server_audio_created_at_ms",
                    "tts_total_ms",
                    "audio_chunk_count",
                    "audio_bytes",
                    "external_api_calls",
                    "cache_hit",
                    "cacheable",
                )
                if key in tts_metrics
            })
            timing["total_backend_ms"] = round(
                (time.perf_counter() - request_started) * 1000.0,
                2,
            )
            timing["first_audio_delivered_ms"] = first_audio_delivered_ms
            timing["eos_to_first_audio_ms"] = eos_to_first_audio_ms
            if "first_tts_text_sent_ms" in tts_metrics:
                timing["phrase_sent_to_google_ms"] = tts_metrics[
                    "first_tts_text_sent_ms"
                ]
            if "google_tts_first_audio_ms" in tts_metrics:
                timing["first_TTS_audio_ms"] = tts_metrics[
                    "google_tts_first_audio_ms"
                ]
            metadata["timing"] = timing
            yield _sse_event({"type": "metadata", **metadata})
            yield _sse_event({"type": "done", **metadata})
            yield "data: [DONE]\n\n"
            completed = True
        finally:
            tts_cancel_event.set()
            if stream_handle is not None:
                close = getattr(stream_handle, "close", None)
                if callable(close):
                    close()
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

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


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
    with _action_context(body.session_id, body.client_timezone) as turn_id:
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
    with _action_context(body.session_id, body.client_timezone) as turn_id:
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
    with _action_context(body.session_id, body.client_timezone) as turn_id:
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
    with _action_context(body.session_id, body.client_timezone) as turn_id:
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
    with _action_context(body.session_id, body.client_timezone) as turn_id:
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
