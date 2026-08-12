"""Deterministic procedure-alias and clarification tests."""

from __future__ import annotations

import sys
from pathlib import Path
from contextlib import contextmanager

from fastapi import BackgroundTasks
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import main
from procedure_resolver import resolve_procedure_alias
from session_state import AgentSessionState, reset_session_states_for_tests, save_session_state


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


def test_representative_aliases_resolve_without_a_model():
    assert resolve_procedure_alias("Is a knee scan covered?")["procedure_code"] == "CPT-73721"
    assert resolve_procedure_alias("What about a heart ultrasound?")["procedure_code"] == "CPT-93306"
    assert resolve_procedure_alias("Will an EKG be covered?")["procedure_code"] == "CPT-93000"


def test_generic_mri_requires_body_part_clarification():
    result = resolve_procedure_alias("Is an MRI covered?")
    assert result["matched"] is False
    assert result["ambiguous"] is True
    assert {option["procedure_code"] for option in result["options"]} == {
        "CPT-73721",
        "CPT-72148",
    }


def test_message_clarifies_ambiguous_procedure_without_running_agent():
    session_id = "phase3-ambiguous"
    save_session_state(AgentSessionState(
        session_id=session_id,
        authenticated=True,
        member_id=17,
        auth_stage="complete",
    ))
    agent_calls = []

    with (
        patched(main, "_get_or_create_db_session", lambda _sid: 1),
        patched(main, "_resolve_procedure_alias", lambda _text: resolve_procedure_alias("Is an MRI covered?")),
        patched(main, "_run_agent_turn", lambda *_args, **_kwargs: agent_calls.append(True)),
        patched(main, "_persist_session_state", lambda *_args: None),
        patched(main, "synthesize_speech", lambda _text: None),
    ):
        response = main.agent_message(
            main.MessageRequest(session_id=session_id, text="Is an MRI covered?"),
            BackgroundTasks(),
        )

    assert agent_calls == []
    assert response.structured_data["type"] == "procedure_clarification"
    assert "which part of the body" in response.reply_text.lower()


def test_matched_procedure_uses_structured_coverage_without_agent():
    session_id = "phase3-matched"
    save_session_state(AgentSessionState(
        session_id=session_id,
        authenticated=True,
        member_id=17,
        auth_stage="complete",
    ))
    captured = []

    def fake_agent(*args, **kwargs):
        captured.append((args, kwargs))
        return (
            "The knee MRI is covered.",
            [{
                "tool": "check_coverage",
                "args": {"procedure_code": "CPT-73721"},
                "result": {
                    "procedure_code": "CPT-73721",
                    "description": "MRI knee without contrast",
                    "is_covered": True,
                    "requires_preauth": True,
                    "cost_sharing_type": "coinsurance",
                    "coinsurance_pct": 10.0,
                    "copay_amount": None,
                },
            }],
            {"llm_ms": 1.0, "tool_ms": 0.0},
        )

    with (
        patched(main, "_get_or_create_db_session", lambda _sid: 1),
        patched(main, "_resolve_procedure_alias", lambda _text: resolve_procedure_alias("knee MRI")),
        patched(main, "_run_agent_turn", fake_agent),
        patched(main, "_get_member_profile", lambda _member_id: {"plan_id": 1}),
        patched(main, "_check_coverage", lambda _plan_id, _procedure_code: {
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
            main.MessageRequest(session_id=session_id, text="Is my knee MRI covered?"),
            BackgroundTasks(),
        )

    assert captured == []
    assert "covered" in response.reply_text.lower()
    assert response.structured_data["type"] == "check_coverage"


def test_mri_body_part_clarification_stays_on_coverage_workflow():
    """A clarification answer must not fall through to provider search."""
    session_id = "phase3-mri-clarification-flow"
    save_session_state(AgentSessionState(
        session_id=session_id,
        authenticated=True,
        member_id=17,
        auth_stage="complete",
    ))
    captured_procedure_codes = []

    def fake_agent(*_args, **kwargs):
        captured_procedure_codes.append(kwargs.get("procedure_code"))
        return (
            "Your lumbar spine MRI is covered under this plan.",
            [{
                "tool": "check_coverage",
                "args": {"procedure_code": "CPT-72148"},
                "result": {
                    "procedure_code": "CPT-72148",
                    "description": "MRI lumbar spine without contrast",
                    "is_covered": True,
                    "requires_preauth": True,
                },
            }],
            {"llm_ms": 1.0, "tool_ms": 0.0},
        )

    with (
        patched(main, "_get_or_create_db_session", lambda _sid: 1),
        patched(main, "_resolve_procedure_alias", resolve_procedure_alias),
        patched(main, "_run_agent_turn", fake_agent),
        patched(main, "_get_member_profile", lambda _member_id: {"plan_id": 1}),
        patched(main, "_check_coverage", lambda _plan_id, _procedure_code: {
            "procedure_code": "CPT-72148",
            "description": "MRI lumbar spine without contrast",
            "is_covered": True,
            "requires_preauth": True,
            "cost_sharing_type": "coinsurance",
            "coinsurance_pct": 10.0,
            "copay_amount": None,
        }),
        patched(main, "_persist_session_state", lambda *_args: None),
        patched(main, "synthesize_speech", lambda _text: None),
    ):
        clarification = main.agent_message(
            main.MessageRequest(session_id=session_id, text="Is an MRI covered?"),
            BackgroundTasks(),
        )
        response = main.agent_message(
            main.MessageRequest(session_id=session_id, text="My spine and back."),
            BackgroundTasks(),
        )

    assert clarification.session_state["pending_procedure_clarification"] is True
    assert clarification.ui_actions == []
    assert captured_procedure_codes == []
    assert response.intent == "coverage_check"
    assert response.structured_data["type"] == "check_coverage"
    assert response.session_state["pending_procedure_clarification"] is False
    assert response.session_state["provider_options"] == []
    assert "provider" not in response.reply_text.lower()


def test_stream_mri_body_part_clarification_stays_on_coverage_workflow():
    """The SSE path must preserve the same clarification boundary."""
    session_id = "phase3-mri-stream-clarification"
    save_session_state(AgentSessionState(
        session_id=session_id,
        authenticated=True,
        member_id=17,
        auth_stage="complete",
    ))
    captured_procedure_codes = []

    def fake_agent(*_args, **kwargs):
        captured_procedure_codes.append(kwargs.get("procedure_code"))
        return (
            "Your lumbar spine MRI is covered under this plan.",
            [{
                "tool": "check_coverage",
                "args": {"procedure_code": "CPT-72148"},
                "result": {"procedure_code": "CPT-72148", "is_covered": True},
            }],
            {"llm_ms": 1.0, "ttft_ms": 1.0, "tool_ms": 0.0},
        )

    with (
        patched(main, "_get_or_create_db_session", lambda _sid: 1),
        patched(main, "_resolve_procedure_alias", resolve_procedure_alias),
        patched(main, "_run_agent_turn", fake_agent),
        patched(main, "_get_member_profile", lambda _member_id: {"plan_id": 1}),
        patched(main, "_check_coverage", lambda _plan_id, _procedure_code: {
            "procedure_code": "CPT-72148",
            "description": "MRI lumbar spine without contrast",
            "is_covered": True,
            "requires_preauth": True,
            "cost_sharing_type": "coinsurance",
            "coinsurance_pct": 10.0,
            "copay_amount": None,
        }),
        patched(main, "_persist_session_state", lambda *_args: None),
    ):
        clarification = TestClient(main.app).post(
            "/agent/stream",
            json={"session_id": session_id, "text": "Is an MRI covered?"},
        )
        response = TestClient(main.app).post(
            "/agent/stream",
            json={"session_id": session_id, "text": "My spine and back."},
        )

    assert clarification.status_code == 200
    assert '"type": "procedure_clarification"' in clarification.text
    assert response.status_code == 200
    assert '"intent": "coverage_check"' in response.text
    assert '"type": "check_coverage"' in response.text
    assert captured_procedure_codes == []


def run_all() -> int:
    tests = [
        test_representative_aliases_resolve_without_a_model,
        test_generic_mri_requires_body_part_clarification,
        test_message_clarifies_ambiguous_procedure_without_running_agent,
        test_matched_procedure_uses_structured_coverage_without_agent,
        test_mri_body_part_clarification_stays_on_coverage_workflow,
        test_stream_mri_body_part_clarification_stays_on_coverage_workflow,
    ]
    failures = []
    for test in tests:
        reset_state()
        try:
            test()
            print(f"[PASS] {test.__name__}")
        except Exception as exc:
            failures.append((test.__name__, exc))
            print(f"[FAIL] {test.__name__}: {exc}")
    print(f"{len(tests) - len(failures)} passed | {len(failures)} failed | {len(tests)} total")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(run_all())
