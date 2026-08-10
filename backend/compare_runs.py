import json
from logger import ANALYTICS_LOG_PATH

with open(ANALYTICS_LOG_PATH, "r", encoding="utf-8") as f:
    records = [json.loads(line) for line in f if line.strip()]

turns_by_session = {}
for r in records:
    if r.get("event_type") == "agent_turn":
        sid = r["session_id"]
        if sid not in turns_by_session:
            turns_by_session[sid] = []
        turns_by_session[sid].append(r)

print("=== Session Timing Comparisons ===")
for sid, turns in turns_by_session.items():
    print(f"\nSession ID: {sid} ({len(turns)} turns)")
    for idx, t in enumerate(turns, 1):
        db_ms = t.get("db_session_ms", 0.0)
        agent_ms = t.get("agent_turn_ms", 0.0)
        tx_ms = t.get("transcript_ms", 0.0)
        tot_ms = t.get("total_duration_ms", 0.0)
        tools = t.get("tools_called", [])
        print(f"  Turn {idx}: Total={tot_ms:7.1f}ms | Agent={agent_ms:7.1f}ms | DB={db_ms:6.1f}ms | Transcript={tx_ms:6.1f}ms | Tools={tools}")
