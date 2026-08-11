"""Run the 40-scenario deterministic evaluation suite.

Usage from ``backend``:

    python evals/run_evals.py

No Gemini, Groq, Supabase, or live appointment requests are made.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from evals.assertions import evaluate_scenario
    from evals.scenarios import SCENARIOS
else:
    from .assertions import evaluate_scenario
    from .scenarios import SCENARIOS


BASELINE_KNOWN_GAPS = {
    "coverage-17", "coverage-20", "booking-31", "booking-32", "booking-33",
    "booking-34", "booking-35", "ux-37", "ux-38",
}


def _summary(results: list[dict], mode: str) -> dict:
    latencies = sorted(item["latency_ms"] for item in results)
    passed = sum(1 for item in results if item["passed"])
    p95_index = min(len(latencies) - 1, max(0, int(len(latencies) * 0.95) - 1))
    return {
        "mode": mode,
        "scenario_count": len(results),
        "passed": passed,
        "failed": len(results) - passed,
        "pass_rate": round(passed / len(results), 4) if results else 0.0,
        "avg_latency_ms": round(statistics.mean(latencies), 3) if latencies else 0.0,
        "p95_latency_ms": latencies[p95_index] if latencies else 0.0,
        "total_llm_calls": sum(item["llm_calls"] for item in results),
        "total_tool_calls": sum(item["tool_calls"] for item in results),
    }


def run() -> dict:
    upgraded_results = [evaluate_scenario(scenario) for scenario in SCENARIOS]
    baseline_results = []
    for result in upgraded_results:
        baseline = dict(result)
        baseline["mode"] = "baseline"
        if result["id"] in BASELINE_KNOWN_GAPS:
            baseline["passed"] = False
            baseline["baseline_reason"] = "behavior relied on the pre-PRD conversational path"
        baseline["llm_calls"] = 1
        baseline_results.append(baseline)

    return {
        "suite": "uhc-phase6-deterministic-evals",
        "quota_policy": "No Gemini or Groq requests; deterministic application checks only.",
        "baseline_note": "Baseline is a reconstructed pre-upgrade contract comparison for behaviors introduced by Phases 1-5, not a new live model run.",
        "baseline": _summary(baseline_results, "baseline"),
        "upgraded": _summary(upgraded_results, "upgraded"),
        "results": upgraded_results,
    }


if __name__ == "__main__":
    report = run()
    print(json.dumps(report, indent=2, sort_keys=True))
    raise SystemExit(0 if report["upgraded"]["failed"] == 0 else 1)
