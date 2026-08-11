"""Evaluation-suite contract test; does not call Gemini, Groq, or Supabase."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evals.run_evals import run


def run_all() -> int:
    report = run()
    assert report["upgraded"]["scenario_count"] == 40
    assert report["upgraded"]["failed"] == 0
    assert report["upgraded"]["total_llm_calls"] == 0
    assert report["baseline"]["scenario_count"] == 40
    print("[PASS] 40 deterministic scenarios; upgraded suite has 0 failures and 0 LLM calls")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_all())
