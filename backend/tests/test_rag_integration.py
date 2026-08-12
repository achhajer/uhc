"""Phase 7 direct evidence-path tests without provider or database calls."""

from __future__ import annotations

import sys
from contextlib import contextmanager
from pathlib import Path

from fastapi import BackgroundTasks

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import main  # noqa: E402
from rag.models import RagResult, RetrievedChunk  # noqa: E402
from rag.router import classify_rag_need  # noqa: E402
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


def _rag_result(plan_id=3):
    plan = {
        "plan_id": plan_id,
        "plan_code": "UHC-NAV-GOLD-2026-AZ",
        "plan_name": "UHC Navigate Gold",
        "plan_year": 2026,
        "effective_date": "2026-01-01",
        "termination_date": None,
        "is_active": True,
    }
    chunk = RetrievedChunk(
        chunk_id=501,
        document_id=42,
        plan_id=plan_id,
        plan_code=plan["plan_code"],
        section_title="Physical Therapy",
        subsection_title=None,
        page_start=None,
        page_end=None,
        chunk_index=0,
        content="The demonstration physical therapy limit is 30 visits per calendar year.",
        embedding_text="physical therapy limit 30 visits",
        token_count=13,
        metadata={"source": "test"},
        content_hash="phase7-test",
        semantic_score=0.9,
        keyword_score=0.7,
        fused_score=0.02,
        semantic_rank=1,
        keyword_rank=1,
        confidence=0.85,
    )
    return RagResult(
        session_id="phase7-rag",
        query="physical therapy annual visit limits",
        resolved_plan=plan,
        chunks=[chunk],
        sections=[
            {
                "section_title": "Physical Therapy",
                "subsection_title": None,
                "chunk_ids": [501],
                "document_id": 42,
            }
        ],
        context_text="[SOURCE 1]\nPlan: UHC-NAV-GOLD-2026-AZ\nPhysical therapy is limited to 30 visits per calendar year.",
        confidence=0.85,
        candidate_count=1,
        timings_ms={
            "embedding_ms": 12.0,
            "search_ms": 8.0,
            "total_ms": 22.0,
        },
    )


def test_direct_rag_message_bypasses_existing_react_graph():
    session_id = "phase7-rag"
    save_session_state(
        AgentSessionState(
            session_id=session_id,
            authenticated=True,
            member_id=17,
            auth_stage="complete",
        )
    )
    captured = {}
    fake_result = _rag_result()

    def fake_retrieve(**kwargs):
        captured["retrieve"] = kwargs
        return fake_result

    def fake_generate(question, evidence_prompt):
        captured["question"] = question
        captured["evidence_prompt"] = evidence_prompt
        return "Your plan allows 30 physical therapy visits per calendar year.", {
            "llm_ms": 2.0,
            "tool_ms": 0.0,
        }

    with (
        patched(main, "_get_or_create_db_session", lambda _sid: 1),
        patched(main, "_run_agent_turn", lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("direct RAG must bypass the ReAct graph")
        )),
        patched(main, "retrieve_plan_context", fake_retrieve),
        patched(main, "generate_evidence_response", fake_generate),
        patched(main, "_persist_session_state", lambda *_args: None),
        patched(main, "synthesize_speech", lambda _text: None),
    ):
        response = main.agent_message(
            main.MessageRequest(
                session_id=session_id,
                text="How many physical therapy visits do I get under my plan?",
            ),
            BackgroundTasks(),
        )

    assert response.reply_text.startswith("Your plan allows 30")
    assert captured["retrieve"]["session_id"] == session_id
    assert captured["retrieve"]["query"] == "physical therapy annual visit limits"
    assert "STRUCTURED FACTS are authoritative" in captured["evidence_prompt"]
    assert "PLAN_CONTEXT_DATA" in captured["evidence_prompt"]
    assert response.rag_used is True
    assert response.sources == [
        {
            "title": "UHC Navigate Gold 2026",
            "section": "Physical Therapy",
            "page_start": None,
            "page_end": None,
            "document_id": 42,
            "chunk_ids": [501],
        }
    ]
    assert response.timing["rag_ms"] >= 0.0


def test_rag_source_metadata_is_compact_and_legacy_responses_keep_defaults():
    sources = main._rag_sources(_rag_result())
    assert sources[0]["title"] == "UHC Navigate Gold 2026"
    assert sources[0]["section"] == "Physical Therapy"
    assert "content" not in sources[0]
    assert "context_text" not in sources[0]

    legacy_response = main.MessageResponse(reply_text="An existing response")
    assert legacy_response.rag_used is False
    assert legacy_response.sources == []
    assert legacy_response.timing is None


def test_mixed_direct_path_combines_structured_coverage_and_plan_context():
    session_id = "phase7-mixed"
    main._session_member_id[session_id] = 17
    route = classify_rag_need(
        "Is my knee MRI covered, and are there restrictions on MRI facilities?",
        {"authenticated": True},
        current_intent="coverage_check",
    )
    profile = {
        "member_id": 17,
        "plan_id": 3,
        "plan_code": "UHC-NAV-GOLD-2026-AZ",
        "plan_name": "UHC Navigate Gold",
        "plan_year": 2026,
        "effective_date": "2026-01-01",
        "termination_date": None,
        "is_active": True,
        "deductible_total": 750,
        "deductible_met": 750,
        "deductible_remaining": 0,
        "oop_max": 3000,
        "oop_met": 300,
        "oop_remaining": 2700,
        "default_coinsurance_pct": 10,
        "specialist_copay": 30,
        "pcp_copay": 15,
    }
    coverage = {
        "procedure_code": "CPT-73721",
        "is_covered": True,
        "requires_preauth": True,
        "cost_sharing_type": "coinsurance",
        "coinsurance_pct": 10.0,
        "copay_amount": None,
    }
    captured = {}

    def fake_generate(question, evidence_prompt):
        captured["prompt"] = evidence_prompt
        return "The MRI is covered, and prior authorization is required.", {
            "llm_ms": 3.0,
            "tool_ms": 0.0,
        }

    with (
        patched(main, "_get_member_profile", lambda _member_id: profile),
        patched(main, "_check_coverage", lambda _plan_id, _code: coverage),
        patched(main, "retrieve_plan_context", lambda **_kwargs: _rag_result()),
        patched(main, "generate_evidence_response", fake_generate),
    ):
        reply, tool_results, timing, result = main._run_direct_rag_turn(
            "Is my knee MRI covered, and are there restrictions on MRI facilities?",
            session_id,
            route,
            procedure_code="CPT-73721",
        )

    assert reply.startswith("The MRI is covered")
    assert result is not None
    assert {item["tool"] for item in tool_results} >= {
        "get_member_profile",
        "check_coverage",
        "search_plan_knowledge",
    }
    assert '"is_covered": true' in captured["prompt"]
    assert "PLAN_CONTEXT_DATA" in captured["prompt"]
    assert timing["llm_ms"] == 3.0


def test_structured_coverage_turn_does_not_call_retrieval():
    session_id = "phase7-structured"
    save_session_state(
        AgentSessionState(
            session_id=session_id,
            authenticated=True,
            member_id=17,
            auth_stage="complete",
        )
    )
    calls = []
    agent_calls = []

    def forbidden_retrieval(**_kwargs):
        calls.append(True)
        raise AssertionError("structured coverage must not call RAG")

    with (
        patched(main, "_get_or_create_db_session", lambda _sid: 1),
        patched(main, "retrieve_plan_context", forbidden_retrieval),
        patched(main, "_resolve_procedure_alias", lambda _text: {
            "matched": True,
            "ambiguous": False,
            "procedure_code": "CPT-73721",
            "description": "MRI knee without contrast",
            "matched_alias": "knee MRI",
        }),
        patched(main, "_run_agent_turn", lambda *_args, **_kwargs: agent_calls.append(True)),
        patched(main, "_get_member_profile", lambda _member_id: {"plan_id": 3}),
        patched(main, "_check_coverage", lambda _plan_id, _code: {
            "procedure_code": "CPT-73721",
            "description": "MRI knee without contrast",
            "is_covered": True,
            "requires_preauth": True,
            "cost_sharing_type": "coinsurance",
            "coinsurance_pct": 10.0,
            "copay_amount": None,
        }),
        patched(main, "_persist_session_state", lambda *_args: None),
        patched(main, "synthesize_speech", lambda _text: None),
    ):
        response = main.agent_message(
            main.MessageRequest(
                session_id=session_id,
                text="Is my knee MRI covered?",
            ),
            BackgroundTasks(),
        )

    assert response.reply_text.startswith("Yes, MRI knee without contrast is covered")
    assert agent_calls == []
    assert calls == []


def test_agent_plan_tool_has_no_plan_id_argument():
    import agent

    assert set(agent.search_plan_knowledge.args) == {"question"}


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
