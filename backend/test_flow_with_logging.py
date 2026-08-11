# -*- coding: utf-8 -*-
"""
test_flow_with_logging.py -- Test multi-turn conversational flow with logging & timing analysis.
"""

import uuid
from fastapi import BackgroundTasks
from main import MessageRequest, agent_message
from logger import ANALYTICS_LOG_PATH
from privacy import redact_sensitive_user_text

def test_full_turn_flow():
    session_id = f"test-flow-{uuid.uuid4().hex[:8]}"
    print(f"=== Starting Multi-Turn Flow Test (session_id={session_id}) ===")

    messages = [
        "Hi, I need help with my knee pain.",
        "My last four SSN digits are 4002.",
        "1959",
        "Is a knee MRI covered under my plan, and how much will it cost?",
        "Can you find in-network orthopedic providers in Phoenix?",
    ]

    for idx, msg_text in enumerate(messages, 1):
        print(f"\n--- Turn {idx}: User >> '{redact_sensitive_user_text(msg_text)}' ---")
        req = MessageRequest(session_id=session_id, text=msg_text)
        bg = BackgroundTasks()
        resp = agent_message(req, bg)
        # Execute background tasks manually in test script
        for task in bg.tasks:
            task.func(*task.args, **task.kwargs)
        safe_text = resp.reply_text[:120].encode('ascii', 'ignore').decode()
        print(f"Assistant >> {safe_text}...")
        if resp.structured_data:
            print(f"Card Rendered >> type: {resp.structured_data.get('type')}")

    print("\n=== Analytics Log Verification ===")
    if os.path.exists(ANALYTICS_LOG_PATH):
        import json
        with open(ANALYTICS_LOG_PATH, "r", encoding="utf-8") as f:
            lines = [json.loads(line) for line in f if line.strip()]
        turns = [l for l in lines if l.get("event_type") == "agent_turn" and l.get("session_id") == session_id]
        print(f"Successfully recorded {len(turns)} agent turns for session {session_id}!")
        for t in turns:
            print(f"  Turn duration: {t['total_duration_ms']:.2f}ms | Tools called: {t['tools_called']}")

if __name__ == "__main__":
    import os
    test_full_turn_flow()
