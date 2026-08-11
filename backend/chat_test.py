# -*- coding: utf-8 -*-
"""
chat_test.py -- Terminal REPL for the Benefits & Coverage Voice Agent.

Usage (interactive):
    cd backend
    python chat_test.py

Usage (scripted / non-interactive):
    python chat_test.py --script

Starts unauthenticated. The agent will ask for authentication details (last 4 SSN + birth year)
before proceeding with benefits/coverage questions.
"""

from __future__ import annotations

import os
import sys
import json
import uuid
import textwrap

try:
    from dotenv import load_dotenv
    load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), ".env"))
except ImportError:
    pass

from langchain_core.messages import HumanMessage, AIMessage, ToolMessage

# Import compiled agent graph
from agent import graph, get_config
from privacy import redact_sensitive_user_text, sanitize_log_payload

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _fmt_json(obj) -> str:
    """Pretty-print a dict/list as compact JSON (2-space indent, 80-col wrap)."""
    raw = json.dumps(obj, default=str, ensure_ascii=False, indent=2)
    if len(raw) > 1200:
        raw = raw[:1200] + "\n  ... (truncated)"
    return raw


def _print_divider(char: str = "-", width: int = 64) -> None:
    print(char * width)


def run_turn(user_text: str, config: dict) -> str:
    """
    Send one user message to the agent, stream all updates, print tool
    call details, and return the agent's final spoken reply.
    """
    print()
    _print_divider()
    print(f"  You: {redact_sensitive_user_text(user_text)}")
    _print_divider()

    final_reply: str = ""
    tool_call_count: int = 0

    for update in graph.stream(
        {"messages": [HumanMessage(content=user_text)]},
        config=config,
        stream_mode="updates",
    ):
        for node_name, node_output in update.items():
            msgs = node_output.get("messages", [])

            if node_name == "tools":
                for msg in msgs:
                    if isinstance(msg, ToolMessage):
                        tool_call_count += 1
                        print(f"\n  [TOOL RESULT] {msg.name}")
                        try:
                            parsed = json.loads(msg.content)
                            print(textwrap.indent(_fmt_json(parsed), "    "))
                        except (json.JSONDecodeError, TypeError):
                            print(f"    {msg.content[:600]}")

            elif node_name == "agent":
                for msg in msgs:
                    if isinstance(msg, AIMessage):
                        for tc in getattr(msg, "tool_calls", []):
                            print(f"\n  [TOOL CALL] {tc['name']}")
                            print(textwrap.indent(
                                _fmt_json(sanitize_log_payload(tc.get("args", {}))), "    "
                            ))
                        if not getattr(msg, "tool_calls", []):
                            if isinstance(msg.content, list):
                                final_reply = "".join(
                                    b.get("text", "") if isinstance(b, dict) else str(b)
                                    for b in msg.content
                                )
                            else:
                                final_reply = str(msg.content)

    print()
    _print_divider("=")
    print(f"  Agent: {final_reply}")
    _print_divider("=")
    return final_reply


# ---------------------------------------------------------------------------
# Interactive REPL
# ---------------------------------------------------------------------------

def run_repl() -> None:
    """Interactive terminal REPL -- keeps state across turns, starting unauthenticated."""
    session_id = f"session-{uuid.uuid4().hex[:8]}"
    config = get_config(session_id)

    print("\n" + "=" * 64)
    print("  Benefits & Coverage Voice Agent -- Terminal REPL")
    print(f"  Session started unauthenticated (id={session_id}).")
    print("  Type 'quit' or press Ctrl+C to exit.")
    print("=" * 64 + "\n")

    while True:
        try:
            user_input = input("  You >> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n  Goodbye.")
            break

        if not user_input:
            continue
        if user_input.lower() in {"quit", "exit", "q"}:
            print("  Goodbye.")
            break

        run_turn(user_input, config)


# ---------------------------------------------------------------------------
# Scripted demo
# ---------------------------------------------------------------------------

def run_scripted() -> None:
    session_id = f"demo-{uuid.uuid4().hex[:8]}"
    config = get_config(session_id)
    print(f"\nStarting scripted session {session_id} ...\n")
    run_turn("Hello, my knee hurts.", config)


if __name__ == "__main__":
    if "--script" in sys.argv or "--demo" in sys.argv:
        run_scripted()
    else:
        run_repl()
