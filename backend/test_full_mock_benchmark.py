# -*- coding: utf-8 -*-
"""
test_full_mock_benchmark.py -- End-to-End Mock Benchmark for all 8 tools & conversation stages.
"""

import os
import json
import time
import uuid
from fastapi import BackgroundTasks
from main import MessageRequest, agent_message
from logger import ANALYTICS_LOG_PATH, APP_LOG_PATH, get_session_log_path
from privacy import redact_sensitive_user_text

def run_full_benchmark():
    session_id = f"benchmark-full-{uuid.uuid4().hex[:8]}"
    print(f"================================================================================")
    print(f"  STARTING FULL END-TO-END MOCK BENCHMARK (session_id={session_id})")
    print(f"================================================================================")

    turns_data = [
        ("Turn 1: Opening Greeting", "Hi, my knee hurts when I climb stairs."),
        ("Turn 2: SSN Last 4", "My last four SSN digits are 4002."),
        ("Turn 3: Birth Year (Auth)", "1959"),
        ("Turn 4: Symptom Specialist Match", "I have severe sharp knee pain when climbing stairs. What specialist should I see?"),
        ("Turn 5: Coverage Check", "Is a knee MRI CPT-73721 covered under my Navigate Gold plan?"),
        ("Turn 6: Out-of-Pocket Cost Estimate", "What will my out of pocket cost be for CPT-73721 estimated at 1100 dollars?"),
        ("Turn 7: Find Providers", "Find in-network Optum orthopedic providers in Phoenix."),
        ("Turn 8: Get Slots & Book Appointment", "Get available slots for provider 17 and book slot 561 for CPT-99213."),
    ]

    benchmark_results = []

    for label, prompt in turns_data:
        print(f"\n>>> Executing {label}...")
        safe_prompt = redact_sensitive_user_text(prompt)
        print(f"    User Prompt: '{safe_prompt}'")
        
        t0 = time.perf_counter()
        req = MessageRequest(session_id=session_id, text=prompt)
        bg = BackgroundTasks()
        
        resp = None
        for attempt in range(3):
            try:
                resp = agent_message(req, bg)
                break
            except Exception as exc:
                if "503" in str(exc) or "429" in str(exc):
                    print(f"    [Rate limit hit, pausing 10s... attempt {attempt+1}]")
                    time.sleep(10)
                else:
                    raise
                    
        if resp is None:
            continue
        
        # Process background tasks synchronously to ensure logs & transcript update
        t0_bg = time.perf_counter()
        for task in bg.tasks:
            task.func(*task.args, **task.kwargs)
        bg_duration_ms = (time.perf_counter() - t0_bg) * 1000.0

        tot_duration_ms = (time.perf_counter() - t0) * 1000.0
        
        card_type = resp.structured_data.get("type") if resp.structured_data else None

        benchmark_results.append({
            "label": label,
            "prompt": safe_prompt,
            "reply_summary": resp.reply_text[:120].replace('\n', ' '),
            "card_type": card_type,
            "api_latency_ms": round(tot_duration_ms - bg_duration_ms, 2),
            "bg_latency_ms": round(bg_duration_ms, 2),
            "total_latency_ms": round(tot_duration_ms, 2),
        })

        print(f"    Reply: {resp.reply_text[:100]}...")
        print(f"    API Latency: {tot_duration_ms - bg_duration_ms:.2f}ms | Card: {card_type}")
        time.sleep(2)

    print("\n" + "=" * 80)
    print("  FULL BENCHMARK SUMMARY & COMPARISON")
    print("=" * 80)

    header = f"{'Turn / Step':<38} | {'Card Type':<22} | {'API Latency':<12} | {'BG Latency':<10}"
    print(header)
    print("-" * len(header))

    for res in benchmark_results:
        c_str = str(res['card_type'] or 'None')
        print(f"{res['label']:<38} | {c_str:<22} | {res['api_latency_ms']:<10.2f}ms | {res['bg_latency_ms']:<8.2f}ms")

    session_log = get_session_log_path(session_id)
    print(f"\nDetailed per-turn pretty log stored at: {session_log}")

if __name__ == "__main__":
    run_full_benchmark()
