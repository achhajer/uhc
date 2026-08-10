# -*- coding: utf-8 -*-
"""
main.py -- FastAPI backend for the Benefits & Coverage Voice Agent.

=== Quick curl test (run from any shell with the server running) ===

  curl -s -X POST http://localhost:8000/agent/message \
    -H "Content-Type: application/json" \
    -d '{"session_id":"test-001","member_id":"1","text":"My knee hurts when I climb stairs"}' \
    | python -m json.tool

  # PowerShell equivalent:
  Invoke-RestMethod -Uri http://localhost:8000/agent/message `
    -Method Post -ContentType "application/json" `
    -Body '{"session_id":"test-001","member_id":"1","text":"My knee hurts when I climb stairs"}'

=== Start the server ===
  cd backend
  uvicorn main:app --reload --port 8000
"""

from __future__ import annotations

import os
import json
import time
import logging
from datetime import datetime, timezone
from typing import Any

try:
    from dotenv import load_dotenv
    load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), ".env"))
except ImportError:
    pass

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from supabase import create_client, Client

# Reuse the compiled graph and config helper from Phase 3 -- do NOT rewrite them.
from agent import graph, get_config

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Supabase client (for conversation_sessions persistence)
# ---------------------------------------------------------------------------
_supabase: Client = create_client(
    os.environ["SUPABASE_URL"],
    os.environ["SUPABASE_KEY"],
)

# ---------------------------------------------------------------------------
# In-memory map: string session_id (API) -> integer DB primary key
# Resets on server restart -- acceptable for a prototype where LangGraph's
# MemorySaver also resets.  Both reset together, so the state stays consistent.
# ---------------------------------------------------------------------------
_db_session_pk: dict[str, int] = {}

# ---------------------------------------------------------------------------
# Structured-data priority for frontend card rendering.
# The last tool result of the highest-priority type in a turn is returned as
# structured_data so the UI can render a card independently of the spoken text.
# ---------------------------------------------------------------------------
_STRUCTURED_PRIORITY = [
    "book_appointment",        # booking confirmation -- highest value
    "get_available_slots",     # slot picker
    "find_innetwork_providers",# provider cards
    "estimate_cost",           # cost breakdown
    "check_coverage",          # coverage card
    "get_member_profile",      # profile (internal; skipped unless nothing else)
    "match_specialist",        # routing-only; never surfaced to frontend
]

# ---------------------------------------------------------------------------
# FastAPI app + CORS
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Benefits & Coverage Voice Agent API",
    description="Agentic backend for UHC member benefits assistance.",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",   # Vite dev server
        "http://localhost:3000",   # fallback
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------

class MessageRequest(BaseModel):
    session_id: str   # client-generated UUID string; used as LangGraph thread_id
    member_id: str    # string from frontend auth layer; coerced to int internally
    text: str


class MessageResponse(BaseModel):
    reply_text: str
    structured_data: dict | None = None   # last relevant tool result + type tag


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_or_create_db_session(session_id: str, member_id: int) -> int:
    """
    Return the integer DB primary key for this session.
    Creates a new conversation_sessions row on first call for a session_id.
    """
    if session_id in _db_session_pk:
        return _db_session_pk[session_id]

    res = (
        _supabase.table("conversation_sessions")
        .insert({
            "member_id":       member_id,
            "authenticated":   True,
            "transcript_json": [],
        })
        .execute()
    )
    pk = res.data[0]["session_id"]
    _db_session_pk[session_id] = pk
    log.info("Created conversation_session pk=%d for session_id=%s", pk, session_id)
    return pk


def _append_to_transcript(db_pk: int, user_text: str, reply_text: str,
                           tool_calls_summary: list[dict]) -> None:
    """Append this turn's messages to the JSONB transcript in Supabase."""
    ts = datetime.now(timezone.utc).isoformat()
    # Fetch current transcript
    res = (
        _supabase.table("conversation_sessions")
        .select("transcript_json")
        .eq("session_id", db_pk)
        .single()
        .execute()
    )
    current: list = res.data.get("transcript_json") or []

    current.append({"role": "user",      "content": user_text,   "ts": ts})
    if tool_calls_summary:
        current.append({"role": "tools", "calls": tool_calls_summary, "ts": ts})
    current.append({"role": "assistant", "content": reply_text,   "ts": ts})

    _supabase.table("conversation_sessions").update(
        {"transcript_json": current}
    ).eq("session_id", db_pk).execute()


def _prime_if_needed(session_id: str, member_id: int) -> None:
    """
    If this LangGraph thread has no messages yet (new session or server restart),
    send a silent priming message so the agent knows the authenticated member_id.
    """
    config = get_config(session_id)
    state = graph.get_state(config)
    existing_msgs = (state.values or {}).get("messages", [])

    if existing_msgs:
        return  # already primed

    prime = (
        f"[SYSTEM] The authenticated member's integer member_id is {member_id}. "
        f"Call get_member_profile with member_id={member_id} (integer) to load "
        f"the member's plan before answering any questions."
    )
    for _ in graph.stream(
        {"messages": [HumanMessage(content=prime)]},
        config=config,
        stream_mode="updates",
    ):
        pass
    log.info("Session %s primed for member_id=%d", session_id, member_id)


def _pick_structured_data(tool_results: list[dict]) -> dict | None:
    """
    From the list of tool results collected this turn, return the highest-
    priority one wrapped with a 'type' tag for frontend card rendering.
    match_specialist is always excluded (routing-only, internal).
    """
    if not tool_results:
        return None

    # Build a lookup: tool_name -> last result for that tool this turn
    by_tool: dict[str, Any] = {}
    for tr in tool_results:
        by_tool[tr["tool"]] = tr["result"]

    for tool_name in _STRUCTURED_PRIORITY:
        if tool_name == "match_specialist":
            continue   # never surface to frontend
        if tool_name in by_tool:
            return {"type": tool_name, "data": by_tool[tool_name]}

    return None


def _run_agent_turn(text: str, session_id: str, member_id: int) -> tuple[str, list[dict]]:
    """
    Stream one turn through the LangGraph agent.

    member_id is threaded into get_config so the dynamic prompt callable in
    agent.py can inject it into the SystemMessage without a priming round-trip.

    Returns:
        reply_text     -- the agent's final spoken reply
        tool_results   -- list of {tool, args, result} dicts collected this turn
    """
    config = get_config(session_id, member_id=member_id)
    reply_text: str = ""
    tool_results: list[dict] = []
    pending_calls: dict[str, dict] = {}

    try:
        for update in graph.stream(
            {"messages": [HumanMessage(content=text)]},
            config=config,
            stream_mode="updates",
        ):
            for node_name, node_output in update.items():
                msgs = node_output.get("messages", [])

                if node_name == "tools":
                    for msg in msgs:
                        if isinstance(msg, ToolMessage):
                            try:
                                result_data = json.loads(msg.content)
                            except (json.JSONDecodeError, TypeError):
                                result_data = msg.content
                            call_meta = pending_calls.pop(msg.tool_call_id, {})
                            tool_results.append({
                                "tool":   msg.name,
                                "args":   call_meta.get("args", {}),
                                "result": result_data,
                            })
                            log.info("Tool %s returned %d chars",
                                     msg.name, len(str(result_data)))

                elif node_name == "agent":
                    for msg in msgs:
                        if isinstance(msg, AIMessage):
                            for tc in getattr(msg, "tool_calls", []):
                                pending_calls[tc["id"]] = {
                                    "tool": tc["name"],
                                    "args": tc.get("args", {}),
                                }
                            if not getattr(msg, "tool_calls", []) and msg.content:
                                reply_text = msg.content

    except Exception as exc:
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

    return reply_text, tool_results



# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health")
def health():
    """Wake-up ping for Render free tier -- returns immediately."""
    return {"status": "ok"}


@app.post("/agent/message", response_model=MessageResponse)
def agent_message(body: MessageRequest):
    """
    Send one user message through the LangGraph agent.

    - Looks up or creates a conversation_sessions row for session_id.
    - Primes the LangGraph thread with the member_id if this is a new session.
    - Runs the message through the agent (reuses Phase 3 graph + MemorySaver).
    - Appends user + assistant messages to transcript_json in Supabase.
    - Returns the spoken reply and the last relevant tool result as structured_data.
    """
    # Coerce member_id to int -- frontend sends it as a string
    try:
        member_id = int(body.member_id)
    except ValueError:
        raise HTTPException(status_code=422, detail="member_id must be a numeric string")

    if not body.text.strip():
        raise HTTPException(status_code=422, detail="text must not be empty")

    t0 = time.perf_counter()

    # 1. Ensure DB session row exists
    db_pk = _get_or_create_db_session(body.session_id, member_id)

    # 2. Run the agent (member_id flows into the dynamic prompt via get_config)
    reply_text, tool_results = _run_agent_turn(body.text, body.session_id, member_id)

    elapsed = time.perf_counter() - t0
    log.info("Turn completed in %.2fs | tools=%d | session=%s",
             elapsed, len(tool_results), body.session_id)

    # 4. Persist transcript to Supabase
    _append_to_transcript(
        db_pk,
        body.text,
        reply_text,
        [{"tool": t["tool"], "args": t["args"]} for t in tool_results],
    )

    # 5. Pick best structured_data for frontend card rendering
    structured_data = _pick_structured_data(tool_results)

    return MessageResponse(
        reply_text=reply_text or "(no reply generated)",
        structured_data=structured_data,
    )
