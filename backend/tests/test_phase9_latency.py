"""Phase 9 streaming and latency instrumentation checks."""

from __future__ import annotations

import json
import sys
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import agent  # noqa: E402
import main  # noqa: E402
from session_state import (  # noqa: E402
    AgentSessionState,
    reset_session_states_for_tests,
    save_session_state,
)


@contextmanager
def patched(obj, name, value):
    original = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, original)


def reset_state():
    reset_session_states_for_tests()
    main._db_session_pk.clear()
    main._session_member_id.clear()
    main._auth_stage.clear()


def test_client_latency_endpoint_accepts_only_supported_metrics():
    captured = []
    with patched(main, "log_latency_event", lambda *args, **kwargs: captured.append((args, kwargs))):
        client = TestClient(main.app)
        accepted = client.post(
            "/agent/analytics/latency",
            json={
                "session_id": "phase9-client",
                "turn_id": "turn-phase9",
                "metric": "eos_to_first_audio_ms",
                "duration_ms": 842.5,
                "input_mode": "voice",
            },
        )
        rejected = client.post(
            "/agent/analytics/latency",
            json={
                "session_id": "phase9-client",
                "turn_id": "turn-phase9",
                "metric": "raw_audio_payload",
                "duration_ms": 10,
            },
        )

    assert accepted.status_code == 200
    assert accepted.json() == {"accepted": True}
    assert rejected.status_code == 422
    assert captured[0][0] == ("client_latency",)
    assert captured[0][1]["turn_id"] == "turn-phase9"
    assert captured[0][1]["duration_ms"] == 842.5


def test_client_audio_delivery_metrics_are_supported():
    metrics = [
        "request_to_first_audio_chunk_received_ms",
        "eos_to_first_audio_chunk_received_ms",
        "request_to_playback_start_ms",
        "eos_to_playback_start_ms",
    ]
    client = TestClient(main.app)
    for metric in metrics:
        response = client.post(
            "/agent/analytics/latency",
            json={
                "session_id": "phase9-audio-metrics",
                "turn_id": "turn-audio-metrics",
                "metric": metric,
                "duration_ms": 12.5,
                "input_mode": "voice",
            },
        )
        assert response.status_code == 200


def test_client_audio_trace_is_structured_and_does_not_store_payload_text():
    captured = []
    with patched(main, "log_latency_event", lambda *args, **kwargs: captured.append((args, kwargs))):
        response = TestClient(main.app).post(
            "/agent/analytics/audio-trace",
            json={
                "session_id": "phase9-trace",
                "turn_id": "turn-trace",
                "trace": {
                    "audio_transport": "sse_base64",
                    "t_client_first_audio_chunk_received": 10.0,
                    "t_first_audio_playback_started": 175.0,
                    "client_audio_startup_ms": 165.0,
                    "audio_underrun_count": 0,
                    "reply_text": "should never be logged",
                },
            },
        )

    assert response.status_code == 200
    assert response.json() == {"accepted": True}
    assert captured[0][0] == ("client_audio_trace",)
    assert captured[0][1]["client_audio_startup_ms"] == 165.0
    assert "reply_text" not in captured[0][1]


def test_client_audio_startup_metrics_are_supported():
    for metric in (
        "client_first_audio_startup_ms",
        "server_audio_to_speaker_ms",
        "network_first_audio_ms",
        "decode_first_chunk_ms",
        "buffer_wait_before_play_ms",
        "audio_context_resume_ms",
        "scheduling_wait_ms",
    ):
        response = TestClient(main.app).post(
            "/agent/analytics/latency",
            json={
                "session_id": "phase9-startup-metrics",
                "turn_id": "turn-startup-metrics",
                "metric": metric,
                "duration_ms": 12.5,
            },
        )
        assert response.status_code == 200


def test_stream_emits_phase9_events_and_preserves_legacy_events():
    session_id = "phase9-stream"
    save_session_state(AgentSessionState(
        session_id=session_id,
        authenticated=True,
        member_id=17,
        auth_stage="complete",
    ))
    events = []

    with (
        patched(main, "_get_or_create_db_session", lambda _sid: 1),
        patched(main, "_run_agent_turn", lambda *_args, **_kwargs: (
            "streamed reply",
            [],
            {"llm_ms": 2.0, "ttft_ms": 1.0, "tool_ms": 0.0},
        )),
        patched(main, "_persist_session_state", lambda *_args: None),
        patched(main, "log_latency_event", lambda *args, **kwargs: events.append((args, kwargs))),
    ):
        response = TestClient(main.app).post(
            "/agent/stream",
            json={
                "session_id": session_id,
                "text": "Tell me about my benefits",
                "client_input_mode": "typed",
            },
        )

    assert response.status_code == 200
    assert '"type": "text_delta"' in response.text
    assert '"text": "streamed reply"' in response.text
    assert '"type": "token"' in response.text
    assert '"type": "done"' in response.text
    assert "data: [DONE]" in response.text
    event_names = [item[0][0] for item in events]
    assert event_names[:4] == [
        "request_received",
        "routing_start",
        "routing_end",
        "first_text",
    ]
    assert "response_stream_start" in event_names
    assert "response_complete" in event_names


def test_langgraph_agent_records_model_ttft():
    class FakeGraph:
        def stream(self, *_args, **_kwargs):
            yield {"agent": {"messages": [AIMessage(content="A short reply.")]}}

    events = []
    with (
        patched(main, "get_graph", lambda **_kwargs: FakeGraph()),
        patched(main, "log_latency_event", lambda *args, **kwargs: events.append((args, kwargs))),
    ):
        reply, tool_results, timing = main._run_agent_turn(
            "Hello",
            "phase9-agent",
        )

    assert reply == "A short reply."
    assert tool_results == []
    assert timing["ttft_ms"] >= 0.0
    event_names = [item[0][0] for item in events]
    assert event_names == [
        "model_request_start",
        "first_model_token",
        "model_complete",
    ]


def test_direct_evidence_stream_records_first_model_token():
    class Chunk:
        def __init__(self, content):
            self.content = content

    class FakeModel:
        def stream(self, _messages):
            yield Chunk("The plan ")
            yield Chunk("allows it.")

    events = []
    original_llm = agent._llm
    agent._llm = FakeModel()
    try:
        with patched(agent, "log_latency_event", lambda *args, **kwargs: events.append((args, kwargs))):
            reply, timing = agent.generate_evidence_response(
                "Does my plan allow this?",
                "<PLAN_CONTEXT_DATA>allows it</PLAN_CONTEXT_DATA>",
            )
    finally:
        agent._llm = original_llm

    assert reply == "The plan allows it."
    assert timing["ttft_ms"] >= 0.0
    assert [item[0][0] for item in events] == [
        "model_request_start",
        "first_model_token",
        "model_complete",
    ]


def test_analytics_reports_latency_percentiles_and_voice_metrics():
    records = [
        {"event_type": "agent_turn", "rag_used": True, "total_duration_ms": 400},
        {
            "event_type": "rag_retrieval",
            "total_rag_ms": 100,
            "embedding_ms": 10,
            "retrieval_ms": 20,
            "confidence": 0.8,
            "status": "ok",
        },
        {
            "event_type": "rag_retrieval",
            "total_rag_ms": 300,
            "embedding_ms": 30,
            "retrieval_ms": 60,
            "confidence": 0.2,
            "status": "unavailable",
        },
        {"event_type": "embedding_end", "cache_hit": True},
        {"event_type": "embedding_end", "cache_hit": False},
        {
            "event_type": "client_latency",
            "metric": "eos_to_first_text_ms",
            "duration_ms": 50,
        },
        {
            "event_type": "client_latency",
            "metric": "eos_to_first_audio_ms",
            "duration_ms": 100,
        },
        {
            "event_type": "client_audio_trace",
            "client_audio_startup_ms": 80,
            "server_audio_to_speaker_ms": 95,
            "network_first_audio_ms": 10,
            "decode_first_chunk_ms": 2,
            "buffer_wait_before_play_ms": 50,
            "audio_context_resume_ms": 0,
            "scheduling_wait_ms": 3,
            "audio_underrun_count": 1,
            "audio_underrun_total_ms": 4,
            "minimum_queue_depth_ms": 40,
            "average_queue_depth_ms": 100,
            "maximum_queue_depth_ms": 180,
        },
    ]
    with TemporaryDirectory() as temp_dir:
        analytics_path = Path(temp_dir) / "analytics.jsonl"
        analytics_path.write_text(
            "".join(json.dumps(record) + "\n" for record in records),
            encoding="utf-8",
        )
        with patched(main, "ANALYTICS_LOG_PATH", str(analytics_path)):
            response = TestClient(main.app).get("/agent/analytics")

    assert response.status_code == 200
    latency = response.json()["latency"]
    assert latency["rag_used_rate"] == 1.0
    assert latency["embedding_cache_hit_rate"] == 0.5
    assert latency["low_confidence_count"] == 1
    assert latency["rag_failure_count"] == 1
    assert latency["rag_total"]["p50_ms"] == 200.0
    assert latency["eos_to_first_text"]["p50_ms"] == 50.0
    assert latency["eos_to_first_audio"]["p95_ms"] == 100.0
    assert latency["client_first_audio_startup"]["p50_ms"] == 80.0
    assert latency["audio_underrun_count"]["p50_ms"] == 1.0


def run_all() -> int:
    tests = [
        value
        for name, value in globals().items()
        if name.startswith("test_") and callable(value)
    ]
    failures = []
    for test in tests:
        reset_state()
        try:
            test()
        except Exception as exc:
            failures.append((test.__name__, exc))
            print(f"[FAIL] {test.__name__}: {exc}")
        else:
            print(f"[PASS] {test.__name__}")
    print(f"{len(tests) - len(failures)} passed | {len(failures)} failed | {len(tests)} total")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(run_all())
