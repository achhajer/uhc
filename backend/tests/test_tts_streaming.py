"""Tests for Google Cloud bidirectional streaming TTS integration."""

from __future__ import annotations

import base64
import asyncio
import json
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from threading import Event

from fastapi.testclient import TestClient
from google.cloud import texttospeech

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import main  # noqa: E402
import tts  # noqa: E402
from intent_router import IntentDecision  # noqa: E402
from session_state import AgentSessionState  # noqa: E402


@contextmanager
def patched(obj, name, value):
    original = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, original)


class FakeStreamingClient:
    def __init__(self, *, fail=False):
        self.calls = []
        self.request_messages = []
        self.first_audio_at = None
        self.complete_at = None
        self.fail = fail

    def streaming_synthesize(self, requests, timeout=None):
        self.calls.append({"timeout": timeout})

        def responses():
            if self.fail:
                raise RuntimeError("fake Google stream failure")
            for request in requests:
                self.request_messages.append(request)
                if request._pb.WhichOneof("streaming_request") != "input":
                    continue
                text_value = request.input.text
                audio = f"audio:{text_value}".encode("utf-8")
                self.first_audio_at = self.first_audio_at or time.perf_counter()
                yield SimpleNamespace(audio_content=audio)
            self.complete_at = time.perf_counter()

        return responses()


def _stream_handle(client, text_chunks, *, cache_text=None):
    return tts.GoogleStreamingTTS(
        client=client,
        texttospeech_module=texttospeech,
    ).stream(
        text_chunks,
        cache_text=cache_text,
        timeline_started_at=time.perf_counter(),
    )


def test_streaming_config_is_sent_once_and_text_is_incremental():
    client = FakeStreamingClient()
    handle = _stream_handle(
        client,
        ["The first sentence. ", "The second sentence."],
    )

    first_audio = next(handle)
    assert first_audio.startswith(b"audio:The first sentence")
    # The second input has not been sent while the first response is being
    # yielded, proving that request and response streams are incremental.
    assert len(client.request_messages) == 2
    remaining_audio = list(handle)

    assert len(remaining_audio) == 1
    assert len(client.calls) == 1
    assert [request._pb.WhichOneof("streaming_request") for request in client.request_messages] == [
        "streaming_config",
        "input",
        "input",
    ]
    config = client.request_messages[0].streaming_config
    assert config.voice.name == "en-US-Chirp3-HD-Sulafat"
    assert config.voice.language_code == "en-US"
    assert config.streaming_audio_config.audio_encoding == texttospeech.AudioEncoding.OGG_OPUS
    assert handle.metrics.audio_chunk_count == 2
    assert handle.metrics.audio_bytes == len(first_audio) + len(remaining_audio[0])
    assert handle.metrics.first_tts_text_sent_ms >= 0.0
    assert handle.metrics.google_tts_first_audio_ms >= 0.0
    assert handle.metrics.tts_total_ms >= 0.0


def test_official_client_is_reused_across_streams():
    clients = []

    def factory(_module):
        client = FakeStreamingClient()
        clients.append(client)
        return client

    streaming_tts = tts.GoogleStreamingTTS(
        texttospeech_module=texttospeech,
        client_factory=factory,
    )
    list(streaming_tts.stream(["First."]))
    list(streaming_tts.stream(["Second."]))

    assert len(clients) == 1
    assert len(clients[0].calls) == 2


def test_first_google_audio_is_available_before_stream_completion():
    client = FakeStreamingClient()
    handle = _stream_handle(client, ["First sentence. ", "Second sentence."])

    next(handle)
    assert client.first_audio_at is not None
    assert client.complete_at is None
    list(handle)
    assert client.complete_at is not None
    assert client.first_audio_at < client.complete_at


def test_static_streaming_audio_is_google_generated_once_then_cached():
    client = FakeStreamingClient()
    phrase = main.INITIAL_GREETING_AUTH_PROMPT
    tts.clear_tts_cache()
    try:
        first = list(_stream_handle(client, [phrase], cache_text=phrase))
        first_metrics = _stream_handle(client, [], cache_text=phrase).metrics
        second_handle = tts.GoogleStreamingTTS(
            client=client,
            texttospeech_module=texttospeech,
        ).stream_text(phrase)
        second = list(second_handle)
        second_metrics = second_handle.metrics
    finally:
        tts.clear_tts_cache()

    assert first == second
    assert len(client.calls) == 1
    assert second_metrics.cache_hit is True
    assert second_metrics.external_api_calls == 0
    assert second_metrics.cacheable is True
    assert first_metrics.cache_hit is False


def test_personalized_streaming_text_is_never_cached():
    client = FakeStreamingClient()
    personalized = "Hi Alice, your MRI is covered under your plan."
    tts.clear_tts_cache()
    try:
        first = list(_stream_handle(client, [personalized]))
        second = list(_stream_handle(client, [personalized]))
    finally:
        tts.clear_tts_cache()

    assert first == second
    assert len(client.calls) == 2


def test_streaming_error_is_reported_and_does_not_return_audio():
    client = FakeStreamingClient(fail=True)
    handle = _stream_handle(client, ["This fails."])
    try:
        list(handle)
    except tts.GoogleStreamingTTSError:
        pass
    else:
        raise AssertionError("expected Google streaming failure")
    assert handle.metrics.error
    assert handle.metrics.audio_chunk_count == 0


def test_cancellation_stops_new_text_inputs_and_closes_stream():
    client = FakeStreamingClient()
    cancelled = Event()
    handle = tts.GoogleStreamingTTS(
        client=client,
        texttospeech_module=texttospeech,
    ).stream(
        ["First sentence. ", "Second sentence."],
        cancel_event=cancelled,
    )

    assert next(handle).startswith(b"audio:First sentence")
    cancelled.set()
    list(handle)
    handle.close()

    assert [request._pb.WhichOneof("streaming_request") for request in client.request_messages] == [
        "streaming_config",
        "input",
    ]


def test_model_sse_forwards_google_audio_chunks_before_done():
    client = FakeStreamingClient()
    session_id = "tts-model-stream"
    state = AgentSessionState(
        session_id=session_id,
        authenticated=True,
        member_id=17,
        auth_stage="complete",
    )
    body = main.MessageRequest(session_id=session_id, text="Tell me about my benefits")
    timeline = {}

    def fake_runner(_text, _session_id, procedure_code=None, on_event=None):
        on_event({"type": "model_text_delta", "text": "First sentence. "})
        time.sleep(0.05)
        on_event({"type": "model_text_delta", "text": "Second sentence."})
        timeline["model_complete_at"] = time.perf_counter()
        return (
            "First sentence. Second sentence.",
            [],
            {
                "llm_ms": 20.0,
                "tool_ms": 0.0,
                "first_model_token_ms": 1.0,
                "first_model_text_delta_ms": 1.0,
                "model_complete_ms": 20.0,
            },
        )

    streaming_tts = tts.GoogleStreamingTTS(
        client=client,
        texttospeech_module=texttospeech,
    )
    original_mode = os.environ.get("GOOGLE_TTS_MODE")
    os.environ["GOOGLE_TTS_MODE"] = "streaming"
    try:
        with (
            patched(main, "_run_agent_turn", fake_runner),
            patched(main, "_sync_state_after_turn", lambda *_args, **_kwargs: state),
            patched(main, "_append_to_transcript", lambda *_args, **_kwargs: None),
            patched(main, "get_google_streaming_tts", lambda: streaming_tts),
        ):
            response = main._stream_model_route_response(
                body=body,
                request_started=time.perf_counter(),
                stream_turn_id="turn-tts-model",
                db_pk=1,
                routing_state=state,
                decision=IntentDecision("general_help", 1.0, reason="test"),
                pre_turn_results=[],
                procedure_code=None,
                routing_ms=1.0,
                db_ms=1.0,
            )
            events = _parse_sse(response.body_iterator)
    finally:
        if original_mode is None:
            os.environ.pop("GOOGLE_TTS_MODE", None)
        else:
            os.environ["GOOGLE_TTS_MODE"] = original_mode

    audio_events = [event for event in events if event.get("type") == "audio_chunk"]
    done_index = next(index for index, event in enumerate(events) if event.get("type") == "done")
    first_audio_index = next(index for index, event in enumerate(events) if event.get("type") == "audio_chunk")
    assert len(audio_events) == 2
    assert first_audio_index < done_index
    assert client.first_audio_at is not None
    assert timeline["model_complete_at"] is not None
    assert client.first_audio_at < timeline["model_complete_at"]
    assert [base64.b64decode(event["audio_content"]) for event in audio_events] == [
        b"audio:First sentence. ",
        b"audio:Second sentence.",
    ]
    assert all(event["turn_id"] == "turn-tts-model" for event in audio_events)
    assert audio_events[0]["server_audio_created_ms"] >= 0.0
    assert audio_events[0]["server_audio_created_at_ms"] > 0
    done = events[done_index]
    assert done["timing"]["tts_stream_open_ms"] >= 0.0
    assert done["timing"]["first_tts_text_sent_ms"] >= 0.0
    assert done["timing"]["google_tts_first_audio_ms"] >= 0.0
    assert done["timing"]["first_audio_chunk_created_ms"] >= 0.0
    assert done["timing"]["tts_total_ms"] >= 0.0
    assert done["timing"]["audio_chunk_count"] == 2
    assert done["timing"]["audio_bytes"] > 0


def _parse_sse(iterator) -> list[dict]:
    if hasattr(iterator, "__aiter__"):
        return asyncio.run(_parse_async_sse(iterator))
    parsed = []
    for chunk in iterator:
        if isinstance(chunk, bytes):
            chunk = chunk.decode("utf-8")
        for line in str(chunk).splitlines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            parsed.append(json.loads(line[6:]))
    return parsed


async def _parse_async_sse(iterator) -> list[dict]:
    parsed = []
    async for chunk in iterator:
        if isinstance(chunk, bytes):
            chunk = chunk.decode("utf-8")
        for line in str(chunk).splitlines():
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            parsed.append(json.loads(line[6:]))
    return parsed


def run_all() -> int:
    tests = [
        value
        for name, value in globals().items()
        if name.startswith("test_") and callable(value)
    ]
    failures = []
    for test in tests:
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
