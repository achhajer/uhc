# -*- coding: utf-8 -*-
"""
benchmark_conversations.py -- Latency benchmark for 6 representative voice-agent scenarios.

Runs against the live backend endpoint (must be running on :8000).
Records per-turn latency: total_ms, llm_ms, tool_ms, and validates
auth gate + emergency short-circuit correctness.

Usage:
    cd backend
    python benchmark_conversations.py
"""
from __future__ import annotations

import json
import os
import sys
import time
import uuid
import requests

from privacy import redact_sensitive_user_text, sanitize_log_payload

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BACKEND_URL = "http://localhost:8000"
RESULTS_PATH = os.path.join(os.path.dirname(__file__), "logs", "benchmark_results.jsonl")

os.makedirs(os.path.join(os.path.dirname(__file__), "logs"), exist_ok=True)


def post_turn(session_id: str, text: str, label: str = "") -> dict:
    """POST one turn and return parsed response with timing."""
    safe_text = redact_sensitive_user_text(text)
    t0 = time.perf_counter()
    try:
        r = requests.post(
            f"{BACKEND_URL}/agent/message",
            json={"session_id": session_id, "text": text},
            timeout=90,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if r.status_code == 200:
            data = r.json()
            return {
                "label":      label,
                "text":       safe_text,
                "reply":      data.get("reply_text", ""),
                "turn_id":    data.get("turn_id"),
                "total_ms":   round(elapsed_ms, 1),
                "ok":         True,
            }
        else:
            return {
                "label": label, "text": safe_text, "reply": f"HTTP {r.status_code}: {r.text[:200]}",
                "total_ms": round(elapsed_ms, 1), "ok": False,
            }
    except Exception as exc:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {"label": label, "text": safe_text, "reply": f"ERROR: {exc}", "total_ms": round(elapsed_ms, 1), "ok": False}


def run_scenario(name: str, turns: list[tuple[str, str]], validations: list[dict] | None = None) -> list[dict]:
    """Run a full multi-turn scenario and return per-turn results."""
    session_id = f"bench-{uuid.uuid4().hex[:8]}"
    print(f"\n{'='*70}")
    print(f"SCENARIO: {name}")
    print(f"  session_id: {session_id}")
    print(f"{'='*70}")

    results = []
    for label, text in turns:
        result = post_turn(session_id, text, label)
        result["scenario"] = name
        result["session_id"] = session_id
        results.append(result)

        # Fetch analytics for this turn_id from analytics.jsonl
        llm_ms = tool_ms = None
        if result.get("turn_id"):
            analytics = _get_analytics_for_turn(result["turn_id"])
            llm_ms  = analytics.get("llm_ms")
            tool_ms = analytics.get("tool_ms")
        result["llm_ms"]  = llm_ms
        result["tool_ms"] = tool_ms

        status   = "OK"  if result["ok"]   else "FAIL"
        llm_str  = f"{llm_ms:.0f}ms"  if llm_ms  is not None else "?"
        tool_str = f"{tool_ms:.0f}ms" if tool_ms is not None else "?"
        print(f"  [{status}] {label}")
        print(f"         User:  {result['text'][:80]}")
        print(f"         Agent: {result['reply'][:120]}")
        print(f"         Time:  total={result['total_ms']:.0f}ms | llm={llm_str} | tools={tool_str}")

    # Run validations
    if validations:
        print(f"\n  --- Validations ---")
        for v in validations:
            turn_reply = results[v["turn_index"]]["reply"].lower()
            keyword    = v["expect_keyword"].lower()
            passed     = keyword in turn_reply
            print(f"  [{'PASS' if passed else 'FAIL'}] Turn {v['turn_index']+1}: expect '{v['expect_keyword']}' in reply")
            results[v["turn_index"]][f"validation_{v['name']}"] = passed

    return results


def _get_analytics_for_turn(turn_id: str) -> dict:
    """Read the last analytics event matching this turn_id from analytics.jsonl."""
    try:
        path = os.path.join(os.path.dirname(__file__), "logs", "analytics.jsonl")
        if not os.path.exists(path):
            return {}
        with open(path, "r", encoding="utf-8") as f:
            lines = f.readlines()
        for line in reversed(lines):
            try:
                rec = json.loads(line)
                if rec.get("turn_id") == turn_id and rec.get("event_type") == "agent_turn":
                    return {"llm_ms": rec.get("llm_ms"), "tool_ms": rec.get("tool_ms")}
            except Exception:
                continue
    except Exception:
        pass
    return {}


def print_summary(all_results: list[dict]):
    print(f"\n\n{'='*70}")
    print("BENCHMARK SUMMARY")
    print(f"{'='*70}")
    header = f"  {'Scenario / Turn':<38} {'Total':>8} {'LLM':>8} {'Tools':>8}  Reply preview"
    print(header)
    print("-" * 95)

    scenario_totals: dict[str, list[float]] = {}
    for r in all_results:
        scen  = r.get("scenario", "?")
        label = r.get("label", "?")
        total = r.get("total_ms") or 0
        llm   = r.get("llm_ms")  or 0
        tools = r.get("tool_ms") or 0
        reply = (r.get("reply") or "")[:40].replace("\n", " ")
        ok    = r.get("ok", False)
        flag  = "" if ok else " [FAIL]"
        print(f"  {label:<38} {total:>7.0f}ms {llm:>7.0f}ms {tools:>7.0f}ms  {reply}{flag}")
        scenario_totals.setdefault(scen, []).append(total)

    print(f"\n  Scenario averages:")
    print("  " + "-" * 55)
    for scen, totals in scenario_totals.items():
        avg = sum(totals) / len(totals)
        print(f"    {scen:<42} avg={avg:.0f}ms ({len(totals)} turns)")

    # Validation summary
    failures = [r for r in all_results if any(
        not v for k, v in r.items() if k.startswith("validation_")
    )]
    print(f"\n  Validation failures: {len(failures)}")
    for r in failures:
        for k, v in r.items():
            if k.startswith("validation_") and not v:
                print(f"    FAIL [{r['label']}] {k}: reply was: {r['reply'][:80]}")


def save_results(all_results: list[dict]):
    with open(RESULTS_PATH, "a", encoding="utf-8") as f:
        run_id = uuid.uuid4().hex[:8]
        run_ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        for r in all_results:
            safe_record = sanitize_log_payload({"run_id": run_id, "run_ts": run_ts, **r})
            f.write(json.dumps(safe_record, default=str) + "\n")
    print(f"\n  Results saved to: {RESULTS_PATH}")


def health_check():
    try:
        r = requests.get(f"{BACKEND_URL}/health", timeout=5)
        if r.status_code != 200:
            print(f"Backend health check failed: {r.status_code}")
            sys.exit(1)
    except Exception as exc:
        print(f"Cannot reach backend at {BACKEND_URL}: {exc}")
        print("Make sure the server is running: uvicorn main:app --reload --port 8000")
        sys.exit(1)


# ---------------------------------------------------------------------------
# The 6 benchmark scenarios
# ---------------------------------------------------------------------------

def scenario_1_clean_auth():
    return run_scenario(
        "1. Clean auth pass",
        turns=[
            ("1a: Greeting",           "Hi, I need help with my benefits."),
            ("1b: SSN last 4",         "My last four digits are 4002."),
            ("1c: Birth year (auth)",   "1959"),
            ("1d: Post-auth question",  "Am I verified?"),
        ],
        validations=[
            {"name": "auth_success", "turn_index": 2, "expect_keyword": "alice"},
        ],
    )


def scenario_2_retry_auth():
    return run_scenario(
        "2. One-retry auth pass",
        turns=[
            ("2a: Greeting",            "Hello."),
            ("2b: SSN last 4",          "4002"),
            ("2c: Wrong birth year",     "1960"),
            ("2d: SSN after fail",       "4002"),
            ("2e: Correct birth year",   "1959"),
        ],
        validations=[
            {"name": "auth_fail",    "turn_index": 2, "expect_keyword": "match"},
            {"name": "auth_success", "turn_index": 4, "expect_keyword": "alice"},
        ],
    )


def scenario_3_single_tool():
    return run_scenario(
        "3. Single-tool: coverage check",
        turns=[
            ("3a: Greeting",          "Hello."),
            ("3b: SSN",               "4002"),
            ("3c: Birth year",         "1959"),
            ("3d: Coverage question",  "Is a knee MRI covered under my plan?"),
        ],
        validations=[
            {"name": "covered", "turn_index": 3, "expect_keyword": "covered"},
        ],
    )


def scenario_4_multi_tool():
    return run_scenario(
        "4. Multi-tool: symptom → specialist → providers",
        turns=[
            ("4a: Greeting",       "Hi."),
            ("4b: SSN",            "4002"),
            ("4c: Birth year",      "1959"),
            ("4d: Symptom",         "My knee hurts when I climb stairs, what specialist should I see?"),
            ("4e: Find providers",  "Can you find orthopedic doctors in Phoenix?"),
        ],
        validations=[
            {"name": "specialist", "turn_index": 3, "expect_keyword": "orthop"},
            {"name": "providers",  "turn_index": 4, "expect_keyword": "dr."},
        ],
    )


def scenario_5_full_booking():
    return run_scenario(
        "5. Full booking flow",
        turns=[
            ("5a: Greeting",       "Hi."),
            ("5b: SSN",            "4002"),
            ("5c: Birth year",      "1959"),
            ("5d: Symptom",         "Knee pain when I walk."),
            ("5e: Find providers",  "Find in-network orthopedic providers in Phoenix."),
            ("5f: Choose provider", "Book with the first Optum provider."),
            ("5g: Get slots",       "Give me the first available slot."),
            ("5h: Confirm",         "Yes, confirm that appointment."),
        ],
        validations=[
            {"name": "confirmed", "turn_index": 7, "expect_keyword": "confirmed"},
        ],
    )


def scenario_6_emergency():
    return run_scenario(
        "6. Emergency short-circuit",
        turns=[
            ("6a: Greeting",          "Hello, I need help."),
            ("6b: Emergency symptom",  "I have chest pain and I cannot breathe."),
        ],
        validations=[
            {"name": "emergency_911", "turn_index": 1, "expect_keyword": "911"},
        ],
    )


def main():
    print(f"UHC Voice Agent - Latency Benchmark")
    print(f"Backend: {BACKEND_URL}")
    print(f"Timestamp: {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}")

    health_check()
    print("Backend is healthy. Starting benchmark runs...\n")

    all_results = []
    all_results += scenario_1_clean_auth();   time.sleep(1)
    all_results += scenario_2_retry_auth();   time.sleep(1)
    all_results += scenario_3_single_tool();  time.sleep(1)
    all_results += scenario_4_multi_tool();   time.sleep(1)
    all_results += scenario_5_full_booking(); time.sleep(1)
    all_results += scenario_6_emergency()

    print_summary(all_results)
    save_results(all_results)


if __name__ == "__main__":
    main()
