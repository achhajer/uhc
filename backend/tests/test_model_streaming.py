"""Focused tests for genuine model-message streaming on /agent/stream."""

from __future__ import annotations

import json
import sys
import time
import asyncio
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, AIMessageChunk, ToolMessage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import main  # noqa: E402
import agent  # noqa: E402
from intent_router import IntentDecision  # noqa: E402
from rag.models import RagResult, RetrievedChunk  # noqa: E402
from session_state import AgentSessionState, reset_session_states_for_tests, save_session_state  # noqa: E402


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


class NoToolGraph:
    def __init__(self):
        self.calls = []

    def stream(self, *_args, **kwargs):
        self.calls.append(kwargs)
        yield (
            "messages",
            (AIMessageChunk(content="The first sentence is available. "), {"langgraph_node": "agent"}),
        )
        time.sleep(0.01)
        yield (
            "messages",
            (AIMessageChunk(content="The second sentence follows."), {"langgraph_node": "agent"}),
        )
        yield (
            "updates",
            {"agent": {"messages": [AIMessage(
                content="The first sentence is available. The second sentence follows."
            )]}},
        )


class ToolGraph:
    def __init__(self):
        self.calls = []

    def stream(self, *_args, **kwargs):
        self.calls.append(kwargs)
        yield (
            "messages",
            (AIMessageChunk(
                content="",
                tool_call_chunks=[{
                    "name": "get_member_profile",
                    "args": '{"member_id": 17}',
                    "id": "call-profile",
                    "index": 0,
                }],
            ), {"langgraph_node": "agent"}),
        )
        yield (
            "updates",
            {"agent": {"messages": [AIMessage(
                content="",
                tool_calls=[{
                    "name": "get_member_profile",
                    "args": {"member_id": 17},
                    "id": "call-profile",
                    "type": "tool_call",
                }],
            )]}},
        )
        yield (
            "updates",
            {"tools": {"messages": [ToolMessage(
                content=json.dumps({"member_id": 17, "plan_name": "Choice"}),
                tool_call_id="call-profile",
                name="get_member_profile",
            )]}},
        )
        yield (
            "messages",
            (AIMessageChunk(content="Your plan is active."), {"langgraph_node": "agent"}),
        )
        yield (
            "updates",
            {"agent": {"messages": [AIMessage(content="Your plan is active.")]}},
        )


def test_no_tool_response_has_incremental_model_deltas_and_true_timing():
    session_id = "stream-no-tool"
    graph = NoToolGraph()
    events = []
    latency = []
    main._session_member_id[session_id] = 17
    with (
        patched(main, "get_graph", lambda **_kwargs: graph),
        patched(main, "log_latency_event", lambda *args, **kwargs: latency.append((args, kwargs))),
    ):
        reply, tool_results, timing = main._run_agent_turn(
            "Tell me about my benefits",
            session_id,
            on_event=events.append,
        )

    assert reply == "The first sentence is available. The second sentence follows."
    assert tool_results == []
    assert [event["type"] for event in events] == [
        "model_text_delta",
        "model_text_delta",
    ]
    assert len(events) == 2
    assert graph.calls[0]["stream_mode"] == ["messages", "updates"]
    assert graph.calls[0]["version"] == "v1"
    first_delta = next(kwargs["first_model_text_delta_ms"] for args, kwargs in latency if args[0] == "first_model_text_delta")
    model_complete = next(kwargs["model_complete_ms"] for args, kwargs in latency if args[0] == "model_complete")
    assert first_delta < model_complete
    assert timing["first_model_text_delta_ms"] < timing["model_complete_ms"]
    main._session_member_id.pop(session_id, None)


def test_tool_response_streams_only_final_text_and_keeps_tool_lifecycle():
    session_id = "stream-tool"
    graph = ToolGraph()
    events = []
    main._session_member_id[session_id] = 17
    with patched(main, "get_graph", lambda **_kwargs: graph):
        reply, tool_results, _timing = main._run_agent_turn(
            "What is my plan?",
            session_id,
            on_event=events.append,
        )

    assert reply == "Your plan is active."
    assert tool_results[0]["tool"] == "get_member_profile"
    assert [event["type"] for event in events] == [
        "tool_start",
        "tool_end",
        "model_text_delta",
    ]
    speech_text = "".join(
        event.get("text", "")
        for event in events
        if event["type"] == "model_text_delta"
    )
    assert "member_id" not in speech_text
    assert "{\"member_id\"" not in speech_text
    assert graph.calls[0]["stream_mode"] == ["messages", "updates"]
    main._session_member_id.pop(session_id, None)


def test_authenticated_member_context_overrides_model_member_id_for_profile_tool():
    """A post-auth model call cannot redirect member-scoped tool access."""
    requested_ids = []

    def fake_profile(member_id):
        requested_ids.append(member_id)
        return {"member_id": member_id, "plan_name": "Choice"}

    member_context_token = agent.active_member_id.set(17)
    try:
        with patched(agent, "_get_member_profile", fake_profile):
            result = agent.get_member_profile.invoke({"member_id": 1})
    finally:
        agent.active_member_id.reset(member_context_token)

    assert requested_ids == [17]
    assert result["member_id"] == 17


def test_agent_turn_binds_authenticated_member_context_before_graph_tools_run():
    session_id = "post-auth-member-binding"
    requested_ids = []

    class ContextCheckingGraph:
        def stream(self, *_args, **_kwargs):
            profile = agent.get_member_profile.invoke({"member_id": 1})
            requested_ids.append(profile["member_id"])
            yield (
                "messages",
                (AIMessageChunk(content="Appointment flow ready."), {"langgraph_node": "agent"}),
            )

    main._session_member_id[session_id] = 17
    with (
        patched(main, "get_graph", lambda **_kwargs: ContextCheckingGraph()),
        patched(agent, "_get_member_profile", lambda member_id: {"member_id": member_id}),
    ):
        reply, _tool_results, _timing = main._run_agent_turn(
            "I want to book an appointment",
            session_id,
        )

    assert reply == "Appointment flow ready."
    assert requested_ids == [17]
    main._session_member_id.pop(session_id, None)


def test_rag_generation_forwards_multiple_text_chunks():
    chunk = RetrievedChunk(
        chunk_id=9,
        document_id=4,
        plan_id=17,
        plan_code="PPO-2026",
        section_title="Imaging",
        subsection_title="MRI",
        page_start=3,
        page_end=4,
        chunk_index=0,
        content="MRI coverage requires prior authorization.",
        embedding_text=None,
        token_count=8,
        metadata={},
        content_hash=None,
        semantic_score=0.9,
        keyword_score=0.8,
        fused_score=0.85,
        semantic_rank=1,
        keyword_rank=1,
        confidence=0.85,
    )
    rag_result = RagResult(
        session_id="rag-stream",
        query="Is an MRI covered?",
        resolved_plan={"plan_id": 17, "plan_name": "Choice"},
        chunks=[chunk],
        sections=[{"title": "Imaging"}],
        context_text=chunk.content,
        confidence=0.85,
        candidate_count=1,
        timings_ms={"embedding_ms": 2.0, "search_ms": 3.0},
    )
    route = SimpleNamespace(
        mode="rag",
        query_hint=None,
        structured_signals=set(),
        reason="plan question",
    )
    events = []

    def fake_generate(_question, _prompt, on_event=None):
        assert on_event is not None
        on_event({"type": "model_text_delta", "text": "MRI coverage "})
        time.sleep(0.01)
        on_event({"type": "model_text_delta", "text": "requires prior authorization."})
        return (
            "MRI coverage requires prior authorization.",
            {
                "llm_ms": 10.0,
                "tool_ms": 0.0,
                "first_model_token_ms": 1.0,
                "first_model_text_delta_ms": 1.0,
                "model_complete_ms": 10.0,
            },
        )

    with (
        patched(main, "retrieve_plan_context", lambda **_kwargs: rag_result),
        patched(main, "build_evidence", lambda **_kwargs: SimpleNamespace(prompt_for=lambda _q: "evidence")),
        patched(main, "generate_evidence_response", fake_generate),
        patched(main, "log_latency_event", lambda *_args, **_kwargs: None),
        patched(main, "log_analytics_event", lambda *_args, **_kwargs: None),
    ):
        reply, tool_results, timing, returned_result = main._run_direct_rag_turn(
            "Is an MRI covered?",
            "rag-stream",
            route,
            on_event=events.append,
        )

    assert reply == "MRI coverage requires prior authorization."
    assert returned_result is rag_result
    assert tool_results[0]["tool"] == "search_plan_knowledge"
    assert [event["text"] for event in events] == [
        "MRI coverage ",
        "requires prior authorization.",
    ]
    assert timing["first_model_text_delta_ms"] < timing["model_complete_ms"]


def test_auth_stream_keeps_unauthenticated_state_and_emits_incremental_text():
    session_id = "stream-auth"
    state = AgentSessionState(
        session_id=session_id,
        authenticated=False,
        auth_stage="awaiting_ssn",
        current_step="verify",
    )
    body = main.MessageRequest(session_id=session_id, text="I need help with my benefits")

    def fake_runner(_text, _session_id, procedure_code=None, on_event=None):
        assert on_event is not None
        on_event({"type": "model_text_delta", "text": "Please tell me "})
        on_event({"type": "model_text_delta", "text": "the last four digits of your SSN."})
        return (
            "Please tell me the last four digits of your SSN.",
            [],
            {
                "llm_ms": 4.0,
                "tool_ms": 0.0,
                "ttft_ms": 1.0,
                "first_model_token_ms": 1.0,
                "first_model_text_delta_ms": 1.0,
                "model_complete_ms": 4.0,
            },
        )

    with (
        patched(main, "_run_agent_turn", fake_runner),
        patched(main, "_sync_state_after_turn", lambda *_args, **_kwargs: state),
        patched(main, "_append_to_transcript", lambda *_args, **_kwargs: None),
    ):
        response = main._stream_model_route_response(
            body=body,
            request_started=time.perf_counter(),
            stream_turn_id="turn-auth",
            db_pk=1,
            routing_state=state,
            decision=IntentDecision("auth", 1.0, reason="verification needed"),
            pre_turn_results=[],
            procedure_code=None,
            routing_ms=1.0,
            db_ms=1.0,
        )
        events = _parse_sse(response.body_iterator)

    deltas = [event for event in events if event.get("type") == "model_text_delta"]
    metadata = next(event for event in events if event.get("type") == "metadata")
    assert len(deltas) == 2
    assert metadata["intent"] == "auth"
    assert metadata["session_state"]["authenticated"] is False
    assert metadata["session_state"]["current_step"] == "verify"


def test_stream_endpoint_emits_incremental_model_events_before_done():
    session_id = "stream-endpoint-no-tool"
    graph = NoToolGraph()
    state = AgentSessionState(
        session_id=session_id,
        authenticated=True,
        member_id=17,
        auth_stage="complete",
    )
    save_session_state(state)
    main._session_member_id[session_id] = 17

    with (
        patched(main, "_get_or_create_db_session", lambda _sid: 1),
        patched(main, "_persist_session_state", lambda *_args: None),
        patched(main, "_append_to_transcript", lambda *_args, **_kwargs: None),
        patched(main, "get_graph", lambda **_kwargs: graph),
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
    events = _parse_sse([response.text])
    model_deltas = [event for event in events if event.get("type") == "model_text_delta"]
    done_index = next(index for index, event in enumerate(events) if event.get("type") == "done")
    assert [event["text"] for event in model_deltas] == [
        "The first sentence is available. ",
        "The second sentence follows.",
    ]
    assert all(index < done_index for index, event in enumerate(events) if event.get("type") == "model_text_delta")
    assert graph.calls[0]["stream_mode"] == ["messages", "updates"]


def test_rag_stream_sse_emits_status_sources_and_model_deltas():
    session_id = "stream-rag-sse"
    state = AgentSessionState(
        session_id=session_id,
        authenticated=True,
        member_id=17,
        auth_stage="complete",
    )
    body = main.MessageRequest(session_id=session_id, text="Is an MRI covered?")
    route = SimpleNamespace(mode="rag", reason="plan question")
    rag_result = object()

    def fake_rag_runner(_text, _session_id, _route, procedure_code=None, on_event=None):
        assert on_event is not None
        on_event({"type": "model_text_delta", "text": "MRI coverage "})
        on_event({"type": "model_text_delta", "text": "requires authorization."})
        return (
            "MRI coverage requires authorization.",
            [{"tool": "search_plan_knowledge", "args": {}, "result": {}}],
            {
                "llm_ms": 3.0,
                "tool_ms": 0.0,
                "ttft_ms": 1.0,
                "first_model_token_ms": 1.0,
                "first_model_text_delta_ms": 1.0,
                "model_complete_ms": 3.0,
                "rag_ms": 2.0,
                "embedding_ms": 0.5,
                "retrieval_ms": 0.8,
            },
            rag_result,
        )

    with (
        patched(main, "_run_direct_rag_turn", fake_rag_runner),
        patched(main, "_rag_sources", lambda _result: [{"title": "MRI section"}]),
        patched(main, "_sync_state_after_turn", lambda *_args, **_kwargs: state),
        patched(main, "_append_to_transcript", lambda *_args, **_kwargs: None),
    ):
        response = main._stream_model_route_response(
            body=body,
            request_started=time.perf_counter(),
            stream_turn_id="turn-rag-sse",
            db_pk=1,
            routing_state=state,
            decision=IntentDecision("insurance_explanation", 1.0, reason="rag"),
            pre_turn_results=[],
            procedure_code=None,
            routing_ms=1.0,
            db_ms=1.0,
            rag_route=route,
        )
        events = _parse_sse(response.body_iterator)

    assert events[0] == {"type": "status", "status": "checking_plan"}
    assert any(event.get("type") == "source" for event in events)
    assert [event["text"] for event in events if event.get("type") == "model_text_delta"] == [
        "MRI coverage ",
        "requires authorization.",
    ]
    done = next(event for event in events if event.get("type") == "done")
    assert done["rag_used"] is True
    assert done["timing"]["model_complete_ms"] == 3.0


def test_stream_endpoint_emergency_precedes_model_and_greeting_paths():
    calls = []

    def fail(*_args, **_kwargs):
        calls.append(True)
        raise AssertionError("model/database path must not run for an emergency")

    with (
        patched(main, "_get_or_create_db_session", fail),
        patched(main, "_run_agent_turn", fail),
    ):
        response = TestClient(main.app).post(
            "/agent/stream",
            json={
                "session_id": "stream-emergency",
                "text": "Hi, I have severe chest pain",
                "client_input_mode": "voice",
            },
        )

    assert response.status_code == 200
    assert "call 911" in response.text.lower()
    assert '"type": "model_text_delta"' not in response.text
    assert calls == []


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
