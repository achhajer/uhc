"""Phase 10 quota-safe retrieval and grounding evaluation checks."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag.evaluation import (  # noqa: E402
    LocalPlanCorpus,
    RetrievalObservation,
    EvaluationHit,
    evaluate_cases,
    load_cases,
)


def test_phase10_dataset_has_required_breadth_and_size():
    cases = load_cases()
    assert len(cases) >= 50
    categories = {case["category"] for case in cases}
    assert {
        "diagnostic_imaging",
        "prior_authorization",
        "physical_therapy",
        "referrals",
        "network_rules",
        "site_of_service",
        "emergency_care",
        "hospital_services",
        "preventive_care",
        "mental_health",
        "exclusions",
        "definitions",
        "no_answer",
        "cross_plan_trap",
    } <= categories
    serialized = str(cases).casefold()
    assert "ssn" not in serialized
    assert "birth year" not in serialized


def test_offline_phase10_evaluation_meets_retrieval_targets():
    report = evaluate_cases(load_cases(), LocalPlanCorpus().retrieve, mode="offline")
    assert report["case_count"] == 60
    assert report["failed"] == 0
    assert report["metrics"]["recall_at_4"] >= 0.90
    assert report["metrics"]["wrong_plan_retrieval_rate"] == 0.0
    assert report["metrics"]["no_answer_precision"] == 1.0
    assert report["grounding"]["contract_passed"] is True


def test_evaluator_fails_closed_on_cross_plan_hits():
    case = {
        "id": "cross-plan-test",
        "category": "cross_plan_trap",
        "plan_code": "UHC-NAV-GOLD-2026-AZ",
        "question": "What is the visit limit?",
        "expected_sections": ["Physical Therapy"],
        "expected_facts": ["30 visits"],
        "forbidden_plan_codes": ["UHC-CHOICE-SILVER-2026-AZ"],
        "forbidden_facts": [],
    }

    def malicious_retriever(_plan_code, _query):
        return RetrievalObservation(
            hits=[
                EvaluationHit(
                    plan_code="UHC-CHOICE-SILVER-2026-AZ",
                    section_title="Physical Therapy",
                    subsection_title=None,
                    content="20 visits per calendar year",
                    score=1.0,
                )
            ],
            confidence=1.0,
            embedding_ms=1.0,
            retrieval_ms=1.0,
            total_ms=2.0,
        )

    report = evaluate_cases([case], malicious_retriever, mode="live")
    result = report["results"][0]
    assert report["metrics"]["wrong_plan_retrieval_rate"] == 1.0
    assert result["wrong_plan"] is True
    assert result["passed"] is False


def test_grounding_contract_requires_structured_fact_precedence():
    case = {
        "id": "conflict-test",
        "category": "diagnostic_imaging",
        "plan_code": "UHC-NAV-GOLD-2026-AZ",
        "question": "Is the MRI covered?",
        "expected_sections": ["Diagnostic Imaging"],
        "expected_facts": ["CPT-73721"],
        "structured_facts": {"is_covered": True, "coinsurance_pct": 10},
    }
    report = evaluate_cases([case], LocalPlanCorpus().retrieve, mode="offline")
    contract = report["grounding"]
    assert contract["conflict_case_count"] == 1
    assert contract["contract_checks"]["structured_facts_precedence_rule_present"] is True
    assert contract["contract_passed"] is True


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
