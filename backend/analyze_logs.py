# -*- coding: utf-8 -*-
"""
analyze_logs.py -- Analyze stored performance logs and tool execution metrics.

Usage:
    python analyze_logs.py
"""

import os
import json
from collections import defaultdict
from logger import ANALYTICS_LOG_PATH, APP_LOG_PATH

def analyze():
    print(f"=== UHC Agent Performance Analytics ===")
    print(f"Reading analytics log: {ANALYTICS_LOG_PATH}")

    if not os.path.exists(ANALYTICS_LOG_PATH):
        print("No analytics log found yet. Run the agent to generate execution logs.")
        return

    turns = []
    tools = []

    with open(ANALYTICS_LOG_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if rec.get("event_type") == "agent_turn":
                    turns.append(rec)
                elif rec.get("event_type") == "tool_execution":
                    tools.append(rec)
            except json.JSONDecodeError:
                pass

    print(f"\n--- General Overview ---")
    print(f"Total Agent Turns Recorded:      {len(turns)}")
    print(f"Total Tool Executions Recorded:  {len(tools)}")

    if turns:
        durations = [t.get("total_duration_ms", 0.0) for t in turns]
        avg_turn = sum(durations) / len(durations)
        max_turn = max(durations)
        min_turn = min(durations)
        print(f"\n--- Turn Response Time Metrics ---")
        print(f"Average Turn Latency: {avg_turn:.2f} ms ({avg_turn/1000:.2f} s)")
        print(f"Min Turn Latency:     {min_turn:.2f} ms ({min_turn/1000:.2f} s)")
        print(f"Max Turn Latency:     {max_turn:.2f} ms ({max_turn/1000:.2f} s)")

        db_ms = sum(t.get("db_session_ms", 0.0) for t in turns) / len(turns)
        agent_ms = sum(t.get("agent_turn_ms", 0.0) for t in turns) / len(turns)
        transcript_ms = sum(t.get("transcript_ms", 0.0) for t in turns) / len(turns)

        print(f"\n--- Turn Stage Breakdown (Averages) ---")
        print(f"  • DB Session Lookup:   {db_ms:.2f} ms")
        print(f"  • Agent (LLM + Tools): {agent_ms:.2f} ms")
        print(f"  • Transcript Persist:  {transcript_ms:.2f} ms")

    if tools:
        print(f"\n--- Tool Execution Performance Ranking ---")
        tool_data = defaultdict(list)
        for tool in tools:
            tool_data[tool["tool_name"]].append(tool.get("duration_ms", 0.0))

        header = f"{'Tool Name':<28} | {'Calls':<6} | {'Avg (ms)':<10} | {'Max (ms)':<10}"
        print(header)
        print("-" * len(header))

        for t_name, d_list in sorted(tool_data.items(), key=lambda x: sum(x[1])/len(x[1]), reverse=True):
            avg_d = sum(d_list) / len(d_list)
            max_d = max(d_list)
            print(f"{t_name:<28} | {len(d_list):<6} | {avg_d:<10.2f} | {max_d:<10.2f}")

    print(f"\nHuman readable logs stored at: {APP_LOG_PATH}")

if __name__ == "__main__":
    analyze()
