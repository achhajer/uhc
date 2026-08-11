# -*- coding: utf-8 -*-
"""
test_auth_flows.py -- Run automated tests for Phase 4.5b conversational auth.

Tests:
1. Successful auth + knee pain -> specialist -> coverage -> booking workflow.
2. Wrong birth year retry -> success.
3. 3 wrong attempts lockout + 4th attempt refusal.
"""

from __future__ import annotations

import os
import sys
import uuid
import json
import textwrap

try:
    from dotenv import load_dotenv
    load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), ".env"))
except ImportError:
    pass

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from agent import graph, get_config
from privacy import redact_sensitive_user_text, sanitize_log_payload


def run_turn(user_text: str, config: dict) -> str:
    print()
    print("-" * 64)
    print(f"  You: {redact_sensitive_user_text(user_text)}")
    print("-" * 64)

    final_reply: str = ""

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
                        print(f"\n  [TOOL RESULT] {msg.name}")
                        try:
                            parsed = json.loads(msg.content)
                            print(textwrap.indent(json.dumps(parsed, indent=2), "    "))
                        except Exception:
                            print(f"    {msg.content[:600]}")

            elif node_name == "agent":
                for msg in msgs:
                    if isinstance(msg, AIMessage):
                        for tc in getattr(msg, "tool_calls", []):
                            print(f"\n  [TOOL CALL] {tc['name']}")
                            print(textwrap.indent(json.dumps(sanitize_log_payload(tc.get("args", {})), indent=2), "    "))
                        if not getattr(msg, "tool_calls", []):
                            final_reply = msg.content

    print()
    print("=" * 64)
    print(f"  Agent: {final_reply}")
    print("=" * 64)
    return final_reply


def test_successful_auth_and_booking():
    print("\n" + "#" * 64)
    print("  TEST 1: Successful Auth + Full Benefits & Booking Flow")
    print("#" * 64)
    session_id = f"test-flow-1-{uuid.uuid4().hex[:6]}"
    config = get_config(session_id)

    turns = [
        "Hi, my knee has been hurting when I climb stairs.",
        "My last four SSN digits are 4002.",
        "1959.",
        "Is a knee MRI covered under my plan?",
        "How much would the MRI actually cost me out of pocket?",
        "Can you find me some orthopedic doctors in Phoenix?",
        "What appointment slots does Dr. Sarah Mitchell have?",
        "Please book the first available slot for me.",
    ]

    for t in turns:
        run_turn(t, config)


def test_retry_and_lockout_flows():
    print("\n" + "#" * 64)
    print("  TEST 2a: Wrong Birth Year -> Retry -> Success")
    print("#" * 64)
    session_id = f"test-flow-2a-{uuid.uuid4().hex[:6]}"
    config = get_config(session_id)

    turns_retry = [
        "Hello",
        "4002",
        "1980",  # wrong birth year
        "4002",  # retry SSN
        "1959",  # correct birth year -> succeeds
    ]
    for t in turns_retry:
        run_turn(t, config)

    print("\n" + "#" * 64)
    print("  TEST 2b: 3 Wrong Attempts Lockout + 4th Refusal")
    print("#" * 64)
    session_id_lock = f"test-flow-2b-{uuid.uuid4().hex[:6]}"
    config_lock = get_config(session_id_lock)

    turns_lockout = [
        "Hello, I need help.",
        "1111",  # SSN
        "1900",  # Wrong attempt 1
        "1111",  # SSN
        "1900",  # Wrong attempt 2
        "1111",  # SSN
        "1900",  # Wrong attempt 3 -> Lockout!
        "Can I try one more time? SSN 4002 and birth year 1959", # 4th attempt -> Refused
    ]
    for t in turns_lockout:
        run_turn(t, config_lock)


if __name__ == "__main__":
    test_successful_auth_and_booking()
    test_retry_and_lockout_flows()
