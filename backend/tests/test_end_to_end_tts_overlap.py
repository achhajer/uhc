"""End-to-end model-delta -> phrase-buffer -> Google-audio overlap tests."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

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


class OverlapGoogleClient:
    """Fake official transport that emits audio one phrase at a time."""

    def __init__(self, audio_delay: float = 0.01):
        self.audio_delay = audio_delay
        self.calls = 0
        self.requests = []
        self.phrases = []
        self.first_audio_at = None
        self.response_complete_at = None

    def streaming_synthesize(self, requests, timeout=None):
        self.calls += 1

        def responses():
            for request in requests:
                self.requests.append(request)
                request_kind = request._pb.WhichOneof("streaming_request")
                if request_kind != "input":
                    continue
                phrase = request.input.text
                self.phrases.append(phrase)
                time.sleep(self.audio_delay)
                if self.first_audio_at is None:
                    self.first_audio_at = time.perf_counter()
                yield SimpleNamespace(audio_content=f"audio:{phrase}".encode())
            self.response_complete_at = time.perf_counter()

        return responses()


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


def _run_overlap_case(question: str, deltas: list[str]) -> tuple[list[dict], OverlapGoogleClient, dict]:
    session_id = "overlap-" + str(abs(hash(question)))
    state = AgentSessionState(
        session_id=session_id,
        authenticated=True,
        member_id=17,
        auth_stage="complete",
    )
    body = main.MessageRequest(
        session_id=session_id,
        text=question,
        client_eos_at_ms=int(time.time() * 1000),
    )
    client = OverlapGoogleClient()
    timeline = {}
    model_started_at = time.perf_counter()

    def fake_runner(_text, _session_id, procedure_code=None, on_event=None):
        assert on_event is not None
        for index, delta in enumerate(deltas):
            on_event({"type": "model_text_delta", "text": delta})
            if index < len(deltas) - 1:
                time.sleep(0.08)
        timeline["model_complete_at"] = time.perf_counter()
        model_complete_ms = (
            timeline["model_complete_at"] - model_started_at
        ) * 1000.0
        return (
            "".join(deltas),
            [],
            {
                "llm_ms": model_complete_ms,
                "tool_ms": 0.0,
                "ttft_ms": 1.0,
                "first_model_token_ms": 1.0,
                "first_model_text_delta_ms": 1.0,
                "model_complete_ms": model_complete_ms,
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
                stream_turn_id="turn-" + session_id,
                db_pk=1,
                routing_state=state,
                decision=IntentDecision("general_help", 1.0, reason="overlap test"),
                pre_turn_results=[],
                procedure_code=None,
                routing_ms=2.0,
                db_ms=1.0,
            )
            events = _parse_sse(response.body_iterator)
    finally:
        if original_mode is None:
            os.environ.pop("GOOGLE_TTS_MODE", None)
        else:
            os.environ["GOOGLE_TTS_MODE"] = original_mode
    return events, client, timeline


def test_knee_pain_starts_google_audio_before_model_completion():
    question = "I have knee pain. What kind of doctor should I see?"
    deltas = [
        "I have knee pain. ",
        "What kind of doctor should I see?",
    ]
    events, client, timeline = _run_overlap_case(question, deltas)

    audio_events = [event for event in events if event.get("type") == "audio_chunk"]
    model_deltas = [event for event in events if event.get("type") == "model_text_delta"]
    done = next(event for event in events if event.get("type") == "done")
    assert len(model_deltas) == 2
    assert len(audio_events) == 2
    assert client.calls == 1
    assert client.phrases == deltas
    assert client.first_audio_at < timeline["model_complete_at"]
    assert done["timing"]["first_speakable_phrase_ms"] < done["timing"]["model_complete_from_request_ms"]
    assert done["timing"]["first_audio_delivered_ms"] is not None
    assert done["timing"]["eos_to_first_audio_ms"] >= 0.0
    assert done["timing"]["phrase_sent_to_google_ms"] >= 0.0
    assert "I have knee pain." in done["reply_text"]
    assert base64.b64decode(audio_events[0]["audio_content"]) == b"audio:I have knee pain. "


def test_mri_prior_authorization_starts_google_audio_before_model_completion():
    question = "Does my plan require prior authorization for an MRI?"
    deltas = [
        "Your plan requires prior authorization for an MRI. ",
        "I can help you check the next steps.",
    ]
    events, client, timeline = _run_overlap_case(question, deltas)

    audio_events = [event for event in events if event.get("type") == "audio_chunk"]
    done = next(event for event in events if event.get("type") == "done")
    assert len(audio_events) == 2
    assert client.first_audio_at < timeline["model_complete_at"]
    assert done["timing"]["first_audio_delivered_ms"] < done["timing"]["model_complete_from_request_ms"]
    assert done["timing"]["eos_to_first_audio_ms"] >= 0.0
    assert "prior authorization" in done["reply_text"]
    assert all("tool_call" not in phrase for phrase in client.phrases)


def test_phrase_buffer_uses_punctuation_word_limits_and_latency_timer():
    config = tts.TTSPhraseConfig(min_words=4, max_words=8, max_phrase_ms=20.0)
    timer_flushes = []
    buffer = main._StreamingPhraseBuffer(
        config=config,
        on_timer_flush=timer_flushes.extend,
    )
    assert buffer.push("I can help") == []
    assert buffer.push(" with that,") == ["I can help with that,"]

    max_buffer = main._StreamingPhraseBuffer(
        config=tts.TTSPhraseConfig(min_words=4, max_words=4, max_phrase_ms=1000.0),
    )
    long_text = "one two three four five six"
    forced = max_buffer.push(long_text)
    remainder = max_buffer.flush()
    assert "".join(forced + remainder) == long_text

    buffer.push("waiting for a paused model")
    time.sleep(0.06)
    buffer.close()
    assert timer_flushes
    assert "waiting for a paused model" in "".join(timer_flushes)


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
