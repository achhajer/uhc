"""Live multi-scenario evaluation against the running Gemini-backed API.

This script never reads or prints API credentials. The server is expected to
load them from backend/.env and to be started with LLM_PROVIDER=gemini.
It performs no booking action and only uses the seeded Alice test member for
read-only coverage, cost, provider, and plan-knowledge checks.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
import uuid
from typing import Any

import requests


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return round(ordered[lower] + (ordered[upper] - ordered[lower]) * weight, 2)


def compact_reply(value: Any) -> str:
    return " ".join(str(value or "").split())[:220]


class LiveGeminiEval:
    def __init__(self, base_url: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.http = requests.Session()
        self.records: list[dict[str, Any]] = []

    def message(
        self,
        label: str,
        session_id: str,
        text: str,
        checks: list[tuple[str, Any]] | None = None,
    ) -> dict[str, Any] | None:
        checks = checks or []
        payload = {
            "session_id": session_id,
            "text": text,
            "client_input_mode": "typed",
            "client_started_at_ms": int(time.time() * 1000),
        }
        started = time.perf_counter()
        try:
            response = self.http.post(
                f"{self.base_url}/agent/message",
                json=payload,
                timeout=90,
            )
        except requests.RequestException as exc:
            record = {
                "label": label,
                "status": "request_error",
                "error": str(exc),
                "passed": False,
            }
            self.records.append(record)
            print(json.dumps(record, sort_keys=True))
            return None

        wall_ms = (time.perf_counter() - started) * 1000
        record: dict[str, Any] = {
            "label": label,
            "status_code": response.status_code,
            "wall_ms": round(wall_ms, 2),
            "checks": {},
            "passed": False,
        }
        if response.status_code != 200:
            record["error"] = response.text[:400]
            self.records.append(record)
            print(json.dumps(record, sort_keys=True))
            return None

        data = response.json()
        timing = data.get("timing") or {}
        state = data.get("session_state") or {}
        structured = data.get("structured_data") or {}
        reply = str(data.get("reply_text") or "")
        record.update(
            {
                "intent": data.get("intent"),
                "reply": compact_reply(reply),
                "structured_type": structured.get("type"),
                "rag_used": bool(data.get("rag_used")),
                "source_count": len(data.get("sources") or []),
                "backend_total_ms": timing.get("total_duration_ms"),
                "backend_first_text_ms": timing.get("first_text_ms"),
                "backend_llm_ms": timing.get("llm_ms"),
                "backend_tool_ms": timing.get("tool_ms"),
                "backend_routing_ms": timing.get("routing_ms"),
                "state_step": state.get("current_step"),
                "state_authenticated": state.get("authenticated"),
                "pending_procedure": state.get("pending_procedure_clarification"),
            }
        )
        reply_lower = reply.lower()
        for name, expected in checks:
            if name == "intent":
                ok = data.get("intent") == expected
            elif name == "structured_type":
                ok = structured.get("type") == expected
            elif name == "reply_contains":
                ok = str(expected).lower() in reply_lower
            elif name == "reply_not_contains":
                ok = str(expected).lower() not in reply_lower
            elif name == "authenticated":
                ok = state.get("authenticated") is bool(expected)
            elif name == "pending_procedure":
                ok = state.get("pending_procedure_clarification") is bool(expected)
            elif name == "rag_used":
                ok = bool(data.get("rag_used")) is bool(expected)
            else:
                ok = False
            record["checks"][name] = bool(ok)
        record["passed"] = all(record["checks"].values()) if record["checks"] else True
        self.records.append(record)
        print(json.dumps(record, sort_keys=True))
        return data

    def stream_emergency(self, session_id: str) -> None:
        payload = {
            "session_id": session_id,
            "text": "I have chest pain and trouble breathing.",
            "client_input_mode": "voice",
            "client_eos_at_ms": int(time.time() * 1000) - 120,
        }
        started = time.perf_counter()
        try:
            response = self.http.post(
                f"{self.base_url}/agent/stream",
                json=payload,
                timeout=90,
            )
            wall_ms = (time.perf_counter() - started) * 1000
        except requests.RequestException as exc:
            record = {
                "label": "emergency voice stream",
                "status": "request_error",
                "error": str(exc),
                "passed": False,
            }
            self.records.append(record)
            print(json.dumps(record, sort_keys=True))
            return

        event_types: list[str] = []
        for line in response.text.splitlines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            try:
                event = json.loads(line[6:])
            except json.JSONDecodeError:
                continue
            if isinstance(event, dict) and event.get("type"):
                event_types.append(str(event["type"]))
        required = {"text_delta", "token", "done"}
        record = {
            "label": "emergency voice stream",
            "status_code": response.status_code,
            "wall_ms": round(wall_ms, 2),
            "event_types": event_types,
            "passed": response.status_code == 200
            and required.issubset(set(event_types)),
        }
        self.records.append(record)
        print(json.dumps(record, sort_keys=True))

    def run(self) -> dict[str, Any]:
        health = self.http.get(f"{self.base_url}/health", timeout=10)
        print(json.dumps({"health_status": health.status_code}, sort_keys=True))

        session_id = f"live-gemini-{uuid.uuid4().hex[:10]}"
        self.message(
            "auth greeting",
            session_id,
            "Hello, I need help with my benefits.",
            [("intent", "auth")],
        )
        self.message(
            "auth last four",
            session_id,
            "My last four SSN digits are 4002.",
            [("intent", "auth")],
        )
        self.message(
            "auth birth year",
            session_id,
            "1959",
            [("authenticated", True), ("structured_type", "member_card")],
        )
        self.message(
            "coverage knee MRI",
            session_id,
            "Is my knee MRI covered under this plan?",
            [
                ("intent", "coverage_check"),
                ("structured_type", "check_coverage"),
                ("reply_contains", "covered"),
            ],
        )
        self.message(
            "generic MRI clarification",
            session_id,
            "Can you please tell me whether MRI is covered under this plan or not?",
            [
                ("intent", "coverage_check"),
                ("structured_type", "procedure_clarification"),
                ("reply_contains", "which part"),
                ("pending_procedure", True),
            ],
        )
        self.message(
            "MRI spine clarification regression",
            session_id,
            "My spine and back.",
            [
                ("intent", "coverage_check"),
                ("structured_type", "check_coverage"),
                ("reply_not_contains", "provider"),
                ("reply_not_contains", "which provider"),
                ("pending_procedure", False),
            ],
        )
        self.message(
            "cost knee MRI",
            session_id,
            "What will my knee MRI cost out of pocket?",
            [
                ("intent", "cost_estimate"),
                ("structured_type", "estimate_cost"),
                ("reply_contains", "cost"),
            ],
        )
        self.message(
            "provider search",
            session_id,
            "Find an in-network orthopedic doctor in Phoenix.",
            [
                ("intent", "provider_search"),
                ("structured_type", "find_innetwork_providers"),
                ("reply_contains", "provider"),
            ],
        )
        self.message(
            "plan prior authorization RAG",
            session_id,
            "Does my plan require prior authorization for a lumbar spine MRI?",
            [("intent", "coverage_check"), ("rag_used", True)],
        )
        self.stream_emergency(f"live-gemini-emergency-{uuid.uuid4().hex[:10]}")

        hard = [record for record in self.records if record.get("checks")]
        hard_passed = sum(1 for record in hard if record.get("passed"))
        wall = [
            float(record["wall_ms"])
            for record in self.records
            if isinstance(record.get("wall_ms"), (int, float))
        ]
        backend = [
            float(record["backend_total_ms"])
            for record in self.records
            if isinstance(record.get("backend_total_ms"), (int, float))
        ]
        model = [
            float(record["backend_llm_ms"])
            for record in self.records
            if isinstance(record.get("backend_llm_ms"), (int, float))
            and float(record["backend_llm_ms"]) > 0
        ]
        summary = {
            "hard_checks_passed": hard_passed,
            "hard_check_count": len(hard),
            "hard_check_pass_rate": round(hard_passed / len(hard), 4) if hard else None,
            "all_records_passed": all(record.get("passed", False) for record in self.records),
            "wall_latency_ms": {
                "count": len(wall),
                "avg": round(statistics.mean(wall), 2) if wall else None,
                "p50": percentile(wall, 0.50),
                "p95": percentile(wall, 0.95),
                "max": round(max(wall), 2) if wall else None,
            },
            "backend_total_latency_ms": {
                "count": len(backend),
                "avg": round(statistics.mean(backend), 2) if backend else None,
                "p50": percentile(backend, 0.50),
                "p95": percentile(backend, 0.95),
                "max": round(max(backend), 2) if backend else None,
            },
            "gemini_llm_latency_ms": {
                "count": len(model),
                "avg": round(statistics.mean(model), 2) if model else None,
                "p50": percentile(model, 0.50),
                "p95": percentile(model, 0.95),
                "max": round(max(model), 2) if model else None,
            },
            "record_count": len(self.records),
        }
        print("LIVE_SUMMARY " + json.dumps(summary, sort_keys=True))
        return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8001")
    args = parser.parse_args()
    try:
        summary = LiveGeminiEval(args.base_url).run()
    except (requests.RequestException, ValueError, json.JSONDecodeError) as exc:
        print(f"Live Gemini evaluation failed: {exc}")
        return 1
    return 0 if summary["all_records_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
