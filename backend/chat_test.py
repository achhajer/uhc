# -*- coding: utf-8 -*-
"""
chat_test.py -- Terminal REPL for the Benefits & Coverage Voice Agent.

Usage (interactive):
    cd backend
    python chat_test.py

Usage (scripted / non-interactive):
    python chat_test.py --script

At startup you'll be asked for a member_id.  Then type messages and
see which tools were called (with args and results) before each agent reply.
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

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _fmt_json(obj) -> str:
    """Pretty-print a dict/list as compact JSON (2-space indent, 80-col wrap)."""
    raw = json.dumps(obj, default=str, ensure_ascii=False, indent=2)
    # trim to reasonable length so the terminal doesn't flood
    if len(raw) > 1200:
        raw = raw[:1200] + "\n  ... (truncated)"
    return raw


def _print_divider(char: str = "-", width: int = 64) -> None:
    print(char * width)


def _prime_session(member_id: int, config: dict) -> None:
    """
    Send an invisible priming message so the LLM knows the member_id and
    immediately loads the member profile before the first user turn.
    This prevents the LLM from guessing IDs.
    """
    prime_text = (
        f"[SYSTEM] The authenticated member's integer member_id is {member_id}. "
        f"Before responding to anything else, call get_member_profile with "
        f"member_id={member_id} (integer, not string) to load plan details."
    )
    for _ in graph.stream(
        {"messages": [HumanMessage(content=prime_text)]},
        config=config,
        stream_mode="updates",
    ):
        pass  # consume priming turn silently


def run_turn(user_text: str, config: dict) -> str:
    """
    Send one user message to the agent, stream all updates, print tool
    call details, and return the agent's final spoken reply.
    """
    print()
    _print_divider()
    print(f"  You: {user_text}")
    _print_divider()

    final_reply: str = ""
    tool_call_count: int = 0

    # stream_mode="updates" gives one dict per graph node execution
    for update in graph.stream(
        {"messages": [HumanMessage(content=user_text)]},
        config=config,
        stream_mode="updates",
    ):
        # Each update is {node_name: {"messages": [...]}}
        for node_name, node_output in update.items():
            msgs = node_output.get("messages", [])

            if node_name == "tools":
                # Tool results -- one ToolMessage per tool that was called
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
                        # Print any pending tool CALLS (before results arrive)
                        for tc in getattr(msg, "tool_calls", []):
                            print(f"\n  [TOOL CALL] {tc['name']}")
                            print(textwrap.indent(
                                _fmt_json(tc.get("args", {})), "    "
                            ))
                        # If no tool calls, this is the final spoken reply
                        if not getattr(msg, "tool_calls", []):
                            final_reply = msg.content

    print()
    _print_divider("=")
    print(f"  Agent: {final_reply}")
    _print_divider("=")
    return final_reply


# ---------------------------------------------------------------------------
# Scripted demo conversation
# ---------------------------------------------------------------------------

DEMO_SCRIPT = [
    "Hi, my knee has been hurting a lot when I climb stairs.",
    "Is a knee MRI covered under my plan?",
    "How much would the MRI actually cost me out of pocket?",
    "Can you find me some orthopedic doctors near me?",
    "What appointment slots does Dr. Sarah Mitchell have?",
    "Please book the first available slot for me.",
]

DEMO_MEMBER_ID = 1   # Alice Carter -- Gold plan, deductible fully met


def run_scripted() -> None:
    """Run the canned demo conversation and print a full transcript."""
    session_id = f"demo-{uuid.uuid4().hex[:8]}"
    config = get_config(session_id)

    print("\n" + "=" * 64)
    print("  SCRIPTED DEMO CONVERSATION")
    print(f"  member_id={DEMO_MEMBER_ID}  session_id={session_id}")
    print("=" * 64)

    # Prime the session so the agent knows the member_id upfront
    print("  [Priming session with member profile...]")
    _prime_session(DEMO_MEMBER_ID, config)

    for utterance in DEMO_SCRIPT:
        run_turn(utterance, config)

    print("\n-- Transcript complete --")


# ---------------------------------------------------------------------------
# Interactive REPL
# ---------------------------------------------------------------------------

def run_repl() -> None:
    """Interactive terminal REPL -- keeps state across turns."""
    print("\n" + "=" * 64)
    print("  Benefits & Coverage Voice Agent -- Terminal REPL")
    print("  Type 'quit' or press Ctrl+C to exit.")
    print("=" * 64)

    try:
        member_id = int(input("\n  Enter member_id: ").strip())
    except (ValueError, EOFError):
        print("  Invalid member_id. Exiting.")
        sys.exit(1)

    session_id = f"session-{uuid.uuid4().hex[:8]}"
    config = get_config(session_id)

    print(f"\n  Loading member profile...")
    _prime_session(member_id, config)
    print(f"  Session started (id={session_id}). Say hello or describe a symptom.\n")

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
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    if "--script" in sys.argv or "--demo" in sys.argv:
        run_scripted()
    else:
        run_repl()
