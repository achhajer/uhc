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

# Reuse the compiled graph and config helper from Phase 3/4.5b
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
# ---------------------------------------------------------------------------
_db_session_pk: dict[str, int] = {}
_session_member_id: dict[str, int] = {}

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

# ---------------------------------------------------------------------------
# FastAPI app + CORS
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Benefits & Coverage Voice Agent API",
    description="Agentic backend for UHC member benefits assistance with conversational auth.",
    version="0.2.0",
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
    session_id: str   # client-generated session UUID/string
    text: str         # user spoken or typed message


class MessageResponse(BaseModel):
    reply_text: str
    structured_data: dict | None = None   # member_card or tool result + type tag


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_or_create_db_session(session_id: str) -> int:
    """
    Return the integer DB primary key for this session.
    Creates a new unauthenticated conversation_sessions row if missing.
    """
    if session_id in _db_session_pk:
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
    log.info("Created unauthenticated conversation_session pk=%d for session_id=%s", pk, session_id)
    return pk


def _append_to_transcript(db_pk: int, user_text: str, reply_text: str,
                           tool_calls_summary: list[dict]) -> None:
    """Append this turn's messages to the JSONB transcript in Supabase."""
    ts = datetime.now(timezone.utc).isoformat()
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


def _pick_structured_data(tool_results: list[dict]) -> dict | None:
    """
    Pick structured data to return to the frontend:
    - { type: "member_card", name, plan_name, preferred_city } when authenticate_member first succeeds
    - Highest-priority non-auth tool result otherwise (providers, cost, slots, booking)
    - null when no card-yielding tool was called this turn
    """
    if not tool_results:
        return None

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


def _run_agent_turn(text: str, session_id: str) -> tuple[str, list[dict]]:
    """
    Stream one turn through the LangGraph agent for the given session_id.
    """
    member_id = _session_member_id.get(session_id)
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

                            # If authentication succeeded, record member_id for subsequent turns
                            if msg.name == "authenticate_member" and isinstance(result_data, dict):
                                if result_data.get("authenticated") and result_data.get("member_id"):
                                    try:
                                        _session_member_id[session_id] = int(result_data["member_id"])
                                    except (ValueError, TypeError):
                                        pass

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
    Send one user message through the LangGraph agent (conversational auth).

    - Looks up or creates an unauthenticated conversation_sessions row for session_id.
    - Runs the message through the agent (reuses graph + MemorySaver per session_id).
    - Appends user + assistant messages to transcript_json in Supabase.
    - Returns spoken reply_text and structured_data (member_card or tool card).
    """
    if not body.text.strip():
        raise HTTPException(status_code=422, detail="text must not be empty")

    t0 = time.perf_counter()

    # 1. Ensure DB session row exists
    db_pk = _get_or_create_db_session(body.session_id)

    # 2. Run the agent turn
    reply_text, tool_results = _run_agent_turn(body.text, body.session_id)

    elapsed = time.perf_counter() - t0
    log.info("Turn completed in %.2fs | tools=%d | session=%s",
             elapsed, len(tool_results), body.session_id)

    # 3. Persist transcript to Supabase
    _append_to_transcript(
        db_pk,
        body.text,
        reply_text,
        [{"tool": t["tool"], "args": t["args"]} for t in tool_results],
    )

    # 4. Pick best structured_data for frontend card rendering
    structured_data = _pick_structured_data(tool_results)

    return MessageResponse(
        reply_text=reply_text or "(no reply generated)",
        structured_data=structured_data,
    )
