"""Safe Phase 10 voice/API smoke test.

This checks the browser-facing voice timing contract against a running backend
without invoking the model, retrieval, TTS provider, or booking tools. Manual
microphone and barge-in verification remains a browser operation.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import uuid

import requests


def _post(base_url: str, path: str, payload: dict) -> requests.Response:
    try:
        return requests.post(f"{base_url.rstrip('/')}{path}", json=payload, timeout=20)
    except requests.RequestException as exc:
        raise RuntimeError(
            f"Could not reach {base_url}. Start the backend before running the voice smoke test."
        ) from exc


def _event_types(body: str) -> list[str]:
    event_types: list[str] = []
    for line in body.splitlines():
        if not line.startswith("data: ") or line == "data: [DONE]":
            continue
        try:
            payload = json.loads(line[6:])
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict) and payload.get("type"):
            event_types.append(str(payload["type"]))
    return event_types


def run(base_url: str) -> dict:
    session_id = f"phase10-voice-smoke-{uuid.uuid4().hex[:10]}"
    eos_at_ms = int(time.time() * 1000) - 125
    request = {
        "session_id": session_id,
        "text": "I have chest pain and trouble breathing.",
        "client_input_mode": "voice",
        "client_eos_at_ms": eos_at_ms,
    }
    message = _post(base_url, "/agent/message", request)
    if message.status_code != 200:
        raise RuntimeError(f"Voice message smoke failed: HTTP {message.status_code} {message.text[:300]}")
    message_json = message.json()
    if message_json.get("intent") != "emergency":
        raise RuntimeError("Emergency voice smoke did not take the safety path")

    stream = _post(base_url, "/agent/stream", request)
    if stream.status_code != 200:
        raise RuntimeError(f"Voice stream smoke failed: HTTP {stream.status_code} {stream.text[:300]}")
    event_types = _event_types(stream.text)
    required_stream_events = {"text_delta", "token", "done"}
    if not required_stream_events <= set(event_types):
        raise RuntimeError(f"Voice stream is missing events: {sorted(required_stream_events - set(event_types))}")

    latency = _post(
        base_url,
        "/agent/analytics/latency",
        {
            "session_id": session_id,
            "turn_id": message_json.get("turn_id"),
            "metric": "eos_to_first_audio_ms",
            "duration_ms": 125,
            "input_mode": "voice",
        },
    )
    if latency.status_code != 200 or latency.json() != {"accepted": True}:
        raise RuntimeError(f"Voice latency telemetry smoke failed: HTTP {latency.status_code}")

    return {
        "session_id": session_id,
        "message_status": message.status_code,
        "stream_status": stream.status_code,
        "intent": message_json.get("intent"),
        "stream_event_types": event_types,
        "latency_status": latency.status_code,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the safe Phase 10 voice API smoke test.")
    parser.add_argument("--base-url", default="http://localhost:8000")
    args = parser.parse_args(argv)
    try:
        print(json.dumps(run(args.base_url), indent=2, sort_keys=True))
    except (RuntimeError, ValueError) as exc:
        print(f"Voice smoke failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
