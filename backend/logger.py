# -*- coding: utf-8 -*-
"""
logger.py -- Structured logging and performance timing for Benefits & Coverage Voice Agent.

Provides:
- Per-conversation log files (`backend/logs/sessions/session_<session_id>.log`)
- Pretty human-readable turn execution summaries with tree breakdown
- Console & File logger (`backend/logs/app.log`)
- Structured JSON Lines analytics logger (`backend/logs/analytics.jsonl`)
- Timing utilities for measuring tool calls and agent turn latency
"""

from __future__ import annotations

import os
import json
import time
import uuid
import logging
import contextvars
from datetime import datetime, timezone
from typing import Any, Callable
from functools import wraps

from privacy import (
    redact_sensitive_user_text,
    sanitize_log_payload,
)

# Ensure logs directory structure exists
LOGS_DIR = os.path.join(os.path.dirname(__file__), "logs")
SESSIONS_LOGS_DIR = os.path.join(LOGS_DIR, "sessions")
os.makedirs(SESSIONS_LOGS_DIR, exist_ok=True)

APP_LOG_PATH = os.path.join(LOGS_DIR, "app.log")
ANALYTICS_LOG_PATH = os.path.join(LOGS_DIR, "analytics.jsonl")

# ---------------------------------------------------------------------------
# ContextVars for thread-safe session & turn tracking
# ---------------------------------------------------------------------------
active_session_id: contextvars.ContextVar[str | None] = contextvars.ContextVar("active_session_id", default=None)
current_turn_tools: contextvars.ContextVar[list[dict] | None] = contextvars.ContextVar("current_turn_tools", default=None)
current_turn_id: contextvars.ContextVar[str | None] = contextvars.ContextVar("current_turn_id", default=None)


def new_turn_id() -> str:
    """Generate a fresh turn_id (short UUID) for cross-phase log correlation."""
    return uuid.uuid4().hex[:12]


# ---------------------------------------------------------------------------
# Standard App Logging Setup
# ---------------------------------------------------------------------------
log = logging.getLogger("uhc_agent")
log.setLevel(logging.INFO)

if not log.handlers:
    formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s (%(filename)s:%(lineno)d): %(message)s"
    )

    # Console Handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(formatter)
    log.addHandler(ch)

    # File Handler for standard logs
    fh = logging.FileHandler(APP_LOG_PATH, encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(formatter)
    log.addHandler(fh)


# ---------------------------------------------------------------------------
# Helpers & Sanitization
# ---------------------------------------------------------------------------
def sanitize_args(
    args: dict[str, Any],
    auth_stage: str | None = None,
) -> dict[str, Any]:
    """Apply the shared privacy sanitizer to tool arguments."""
    return sanitize_log_payload(args, auth_stage=auth_stage)


def get_session_log_path(session_id: str) -> str:
    """
    Return path to the session-specific log file.
    Sanitizes session_id to safe filename characters.
    """
    safe_id = "".join(c for c in session_id if c.isalnum() or c in ("-", "_"))
    return os.path.join(SESSIONS_LOGS_DIR, f"session_{safe_id}.log")


# ---------------------------------------------------------------------------
# Structured Analytics Logger (JSON Lines)
# ---------------------------------------------------------------------------
def log_analytics_event(
    event_type: str,
    data: dict[str, Any],
    turn_id_override: str | None = None,
) -> None:
    """
    Append a single structured JSON record to analytics.jsonl.
    Automatically includes turn_id from context if available.
    """
    turn_id = (
        turn_id_override
        if turn_id_override is not None
        else current_turn_id.get()
    )
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event_type": event_type,
        "turn_id": turn_id,
        **sanitize_log_payload(data),
    }
    try:
        with open(ANALYTICS_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=str) + "\n")
    except Exception as exc:
        log.error("Failed to write analytics log event: %s", exc)


def log_latency_event(
    event_type: str,
    *,
    session_id: str | None = None,
    turn_id: str | None = None,
    duration_ms: float | None = None,
    status: str | None = None,
    **data: Any,
) -> None:
    """Write one privacy-safe latency span with a stable turn correlation."""
    payload: dict[str, Any] = {}
    if session_id is not None:
        payload["session_id"] = session_id
    if duration_ms is not None:
        payload["duration_ms"] = round(float(duration_ms), 2)
    if status is not None:
        payload["status"] = status
    payload.update(data)
    log_analytics_event(event_type, payload, turn_id_override=turn_id)


def log_tool_execution(
    tool_name: str,
    duration_ms: float,
    args: dict[str, Any],
    success: bool,
    result_summary: Any = None,
    error: str | None = None,
    session_id: str | None = None,
) -> None:
    """
    Log structured metrics for an individual tool execution.
    """
    clean_args = sanitize_args(args)
    sess_id = session_id or active_session_id.get()
    clean_result = sanitize_log_payload(result_summary)
    clean_error = sanitize_log_payload({"error": error}).get("error")
    
    tool_event = {
        "session_id": sess_id,
        "tool_name": tool_name,
        "duration_ms": round(duration_ms, 2),
        "success": success,
        "args": clean_args,
        "result_summary": clean_result,
        "error": clean_error,
    }

    # Record in active turn context if present
    turn_tools = current_turn_tools.get()
    if turn_tools is not None:
        turn_tools.append(tool_event)

    log_msg = (
        f"[TOOL] {tool_name} completed in {duration_ms:.2f}ms | "
        f"status={'SUCCESS' if success else 'ERROR'} | session={sess_id}"
    )
    if clean_error:
        log_msg += f" | error={clean_error}"
    log.info(log_msg)

    log_analytics_event(
        event_type="tool_execution",
        data={
            "session_id": sess_id,
            "tool_name": tool_name,
            "duration_ms": round(duration_ms, 2),
            "success": success,
            "args": clean_args,
            "result_summary": str(clean_result)[:200] if clean_result is not None else None,
            "error": clean_error,
        },
    )


def time_tool(func: Callable) -> Callable:
    """
    Decorator to automatically time and log execution of tool functions.
    """
    @wraps(func)
    def wrapper(*args, **kwargs):
        session_id = kwargs.get("session_id") or active_session_id.get()

        arg_names = func.__code__.co_varnames[:func.__code__.co_argcount]
        call_args = dict(zip(arg_names, args))
        call_args.update(kwargs)

        t0 = time.perf_counter()
        log_latency_event(
            "tool_start",
            session_id=session_id,
            tool_name=func.__name__,
        )
        success = False
        result = None
        error_msg = None
        
        try:
            result = func(*args, **kwargs)
            success = True
            return result
        except Exception as exc:
            error_msg = str(exc)
            raise
        finally:
            duration_ms = (time.perf_counter() - t0) * 1000.0
            log_latency_event(
                "tool_end",
                session_id=session_id,
                duration_ms=duration_ms,
                status="success" if success else "error",
                tool_name=func.__name__,
            )
            log_tool_execution(
                tool_name=func.__name__,
                duration_ms=duration_ms,
                args=call_args,
                success=success,
                result_summary=result,
                error=error_msg,
                session_id=session_id,
            )

    return wrapper


# ---------------------------------------------------------------------------
# Pretty Per-Session Conversation Logger
# ---------------------------------------------------------------------------
def write_session_turn_log(
    session_id: str,
    user_prompt: str,
    reply_text: str,
    db_session_ms: float,
    agent_turn_ms: float,
    transcript_ms: float,
    total_duration_ms: float,
    tools_called: list[dict],
    auth_stage: str | None = None,
) -> str:
    """
    Format and append a pretty, readable turn log to the session-specific log file.
    Returns the log path.
    """
    log_file_path = get_session_log_path(session_id)
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    lines = []
    lines.append("=" * 80)
    lines.append(f"CONVERSATION SESSION : {session_id}")
    lines.append(f"TIMESTAMP            : {now_str}")
    safe_user_prompt = redact_sensitive_user_text(user_prompt, auth_stage=auth_stage)
    safe_reply_text = redact_sensitive_user_text(reply_text, auth_stage=auth_stage)
    safe_tools_called = sanitize_log_payload(tools_called, auth_stage=auth_stage)
    lines.append(f"USER PROMPT          : \"{safe_user_prompt}\"")
    lines.append("=" * 80)
    lines.append("")
    lines.append("[TIMING & METHOD EXECUTION BREAKDOWN]")
    lines.append("-" * 80)
    lines.append(f"⏱️  1. DB Session Retrieval         : {db_session_ms:>8.2f} ms  | Status: SUCCESS")
    lines.append(f"⏱️  2. Agent Execution (LLM + Tools): {agent_turn_ms:>8.2f} ms  | Status: SUCCESS")

    if safe_tools_called:
        for idx, tool in enumerate(safe_tools_called, 1):
            is_last_tool = (idx == len(safe_tools_called))
            t_prefix = "└─" if is_last_tool else "├─"
            c_prefix = "  " if is_last_tool else "│ "

            lines.append(f"       {t_prefix} Tool Call #{idx}: {tool['tool_name']}")
            lines.append(f"       {c_prefix} ├─ Duration : {tool['duration_ms']:.2f} ms")
            lines.append(f"       {c_prefix} ├─ Status   : {'SUCCESS' if tool['success'] else 'ERROR'}")
            lines.append(f"       {c_prefix} ├─ Args     : {json.dumps(tool['args'])}")
            
            res_str = json.dumps(tool['result_summary']) if isinstance(tool['result_summary'], (dict, list)) else str(tool['result_summary'])
            if len(res_str) > 150:
                res_str = res_str[:147] + "..."
            lines.append(f"       {c_prefix} └─ Output   : {res_str}")
            if not is_last_tool:
                lines.append(f"       {c_prefix}")

    lines.append(f"⏱️  3. Transcript Persist (Supabase) : {transcript_ms:>8.2f} ms  | Status: SUCCESS")
    lines.append("-" * 80)
    lines.append(f"TOTAL TURN LATENCY                  : {total_duration_ms:>8.2f} ms ({total_duration_ms/1000.0:.2f} s)")
    lines.append("-" * 80)
    lines.append("")
    lines.append("[AGENT SPOKEN REPLY]")
    lines.append(f"\"{safe_reply_text}\"")
    lines.append("=" * 80)
    lines.append("\n\n")

    log_entry = "\n".join(lines)

    try:
        with open(log_file_path, "a", encoding="utf-8") as f:
            f.write(log_entry)
    except Exception as exc:
        log.error("Failed to write to session log %s: %s", log_file_path, exc)

    return log_file_path
