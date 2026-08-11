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

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from supabase import create_client, Client

# Reuse the compiled graph and config helper from Phase 3/4.5b
from agent import graph, get_graph, get_config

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
    write_session_turn_log,
)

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
    turn_id: str | None = None            # for frontend latency correlation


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
        .execute()
    )
    if not res.data:
        return
    current: list = res.data[0].get("transcript_json") or []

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


def _run_agent_turn(text: str, session_id: str) -> tuple[str, list[dict], dict]:
    """
    Stream one turn through the LangGraph agent for the given session_id.
    Returns (reply_text, tool_results, timing_ms) where timing_ms contains:
      llm_ms: pure LLM time (first to last AI message)
      tool_ms: cumulative tool execution time
    """
    member_id = _session_member_id.get(session_id)
    config = get_config(session_id, member_id=member_id)
    # P1.1: Select graph based on auth state — pre-auth gets 1 tool, post-auth gets all 8
    active_graph = get_graph(is_authenticated=member_id is not None)
    reply_text: str = ""
    tool_results: list[dict] = []
    pending_calls: dict[str, dict] = {}

    # Latency checkpoints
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
                    t_tool_total += (time.perf_counter() - t_tool_node_start) * 1000.0

                elif node_name == "agent":
                    for msg in msgs:
                        if isinstance(msg, AIMessage):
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

    llm_ms   = round((t_llm_end - t_llm_start) * 1000.0, 2) if t_llm_start and t_llm_end else 0.0
    timing   = {"llm_ms": llm_ms, "tool_ms": round(t_tool_total, 2)}
    return reply_text, tool_results, timing


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health")
def health():
    """Wake-up ping for Render free tier -- returns immediately."""
    return {"status": "ok"}


@app.get("/agent/analytics")
def agent_analytics():
    """
    Retrieve performance analytics, call counts, average latencies, and tool breakdowns.
    """
    if not os.path.exists(ANALYTICS_LOG_PATH):
        return {
            "total_turns": 0,
            "total_tool_executions": 0,
            "avg_turn_duration_ms": 0.0,
            "tools_breakdown": {},
            "recent_events": [],
        }

    turns = []
    tools = []
    
    try:
        with open(ANALYTICS_LOG_PATH, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                    if record.get("event_type") == "agent_turn":
                        turns.append(record)
                    elif record.get("event_type") == "tool_execution":
                        tools.append(record)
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

    return {
        "total_turns": len(turns),
        "total_tool_executions": len(tools),
        "avg_turn_duration_ms": round(avg_turn_ms, 2),
        "tools_breakdown": tool_stats,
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

    t_sess_token  = active_session_id.set(body.session_id)
    t_tools_token = current_turn_tools.set([])
    turn_id       = new_turn_id()
    t_tid_token   = current_turn_id.set(turn_id)

    try:
        t_start = time.perf_counter()

        # 1. Ensure DB session row exists
        t0_db = time.perf_counter()
        db_pk = _get_or_create_db_session(body.session_id)
        db_session_ms = (time.perf_counter() - t0_db) * 1000.0

        # 2. Run the agent turn
        t0_agent = time.perf_counter()
        reply_text, tool_results, turn_timing = _run_agent_turn(body.text, body.session_id)
        agent_turn_ms = (time.perf_counter() - t0_agent) * 1000.0

        # 3. Pick best structured_data for frontend card rendering
        structured_data = _pick_structured_data(tool_results)

        total_duration_ms = (time.perf_counter() - t_start) * 1000.0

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
        )

        # Log turn level performance metrics to analytics.jsonl
        log_analytics_event(
            event_type="agent_turn",
            data={
                "session_id": body.session_id,
                "db_pk": db_pk,
                "user_text_len": len(body.text),
                "reply_text_len": len(reply_text),
                "tools_called": [t["tool"] for t in tool_results],
                "tool_count": len(tool_results),
                "db_session_ms": round(db_session_ms, 2),
                "agent_turn_ms": round(agent_turn_ms, 2),
                "llm_ms":        turn_timing["llm_ms"],
                "tool_ms":       turn_timing["tool_ms"],
                "total_duration_ms": round(total_duration_ms, 2),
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
        )

        return MessageResponse(
            reply_text=reply_text or "(no reply generated)",
            structured_data=structured_data,
            turn_id=turn_id,
        )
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

    def event_generator():
        reply_text, tool_results = _run_agent_turn(body.text, body.session_id)
        structured_data = _pick_structured_data(tool_results)
        
        # Send text payload
        yield f"data: {json.dumps({'type': 'token', 'content': reply_text})}\n\n"
        
        # Send structured data payload if present
        if structured_data:
            yield f"data: {json.dumps({'type': 'structured_data', 'data': structured_data})}\n\n"
            
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")
