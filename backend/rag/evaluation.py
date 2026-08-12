"""Quota-safe Phase 10 retrieval and grounding evaluation helpers.

The offline evaluator reads the checked-in synthetic plan documents and uses a
small deterministic lexical retriever.  This makes the evaluation repeatable,
fast, and safe to run in CI without Gemini, Groq, Supabase, or appointment
side effects.  The live adapter is opt-in and accepts authenticated session
IDs so production retrieval still resolves plan identity on the server.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from rag.chunker import chunk_markdown
    from rag.evidence import EVIDENCE_RULES
else:
    from .chunker import chunk_markdown
    from .evidence import EVIDENCE_RULES


BACKEND_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CASES_PATH = BACKEND_ROOT / "evals" / "rag_cases.json"
DEFAULT_REPORT_PATH = BACKEND_ROOT / "evals" / "phase10_rag_report.json"
NO_ANSWER_CONFIDENCE_THRESHOLD = 0.10

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*", flags=re.IGNORECASE)
_STOPWORDS = frozenset(
    {
        "a",
        "about",
        "am",
        "an",
        "and",
        "are",
        "can",
        "does",
        "for",
        "get",
        "how",
        "i",
        "in",
        "is",
        "my",
        "of",
        "on",
        "or",
        "the",
        "to",
        "under",
        "what",
        "where",
        "which",
        "will",
        "with",
        "would",
        "your",
    }
)


@dataclass(frozen=True)
class EvaluationHit:
    plan_code: str
    section_title: str
    subsection_title: str | None
    content: str
    score: float

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RetrievalObservation:
    hits: list[EvaluationHit]
    confidence: float
    embedding_ms: float
    retrieval_ms: float
    total_ms: float


def _tokens(text: str) -> list[str]:
    return [
        token.casefold()
        for token in _TOKEN_RE.findall(text or "")
        if token.casefold() not in _STOPWORDS and len(token) > 1
    ]


def _contains_fact(content: str, fact: str) -> bool:
    return fact.casefold() in content.casefold()


def _section_matches(expected: str, actual: str) -> bool:
    expected_value = expected.casefold().strip()
    actual_value = actual.casefold().strip()
    return expected_value == actual_value or expected_value in actual_value


def _percentile(values: Iterable[float], fraction: float) -> float | None:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return None
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return round(ordered[lower] + (ordered[upper] - ordered[lower]) * weight, 2)


def _distribution(values: Iterable[float]) -> dict[str, Any]:
    materialized = [float(value) for value in values]
    return {
        "count": len(materialized),
        "avg_ms": round(statistics.mean(materialized), 2) if materialized else None,
        "p50_ms": _percentile(materialized, 0.50),
        "p95_ms": _percentile(materialized, 0.95),
    }


def load_cases(path: str | Path = DEFAULT_CASES_PATH) -> list[dict[str, Any]]:
    """Load and validate the Phase 10 dataset before evaluating it."""
    case_path = Path(path)
    with case_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, list):
        raise ValueError("RAG evaluation dataset must be a JSON array")
    if len(payload) < 50:
        raise ValueError(
            f"RAG evaluation dataset must contain at least 50 cases; found {len(payload)}"
        )

    required = {"id", "plan_code", "question", "expected_sections", "expected_facts"}
    seen_ids: set[str] = set()
    for index, case in enumerate(payload, start=1):
        if not isinstance(case, dict):
            raise ValueError(f"Case {index} must be an object")
        missing = sorted(required - set(case))
        if missing:
            raise ValueError(f"Case {index} is missing: {', '.join(missing)}")
        case_id = str(case["id"])
        if case_id in seen_ids:
            raise ValueError(f"Duplicate RAG evaluation case id: {case_id}")
        seen_ids.add(case_id)
        if not str(case["question"]).strip():
            raise ValueError(f"Case {case_id} has an empty question")
        for field in ("expected_sections", "expected_facts", "forbidden_plan_codes", "forbidden_facts"):
            if field in case and not isinstance(case[field], list):
                raise ValueError(f"Case {case_id}.{field} must be an array")
        if case.get("no_answer") and case.get("expected_sections"):
            raise ValueError(f"No-answer case {case_id} cannot require a section")
        if str(case["plan_code"]) in case.get("forbidden_plan_codes", []):
            raise ValueError(f"Case {case_id} forbids its requested plan")
    return payload


class LocalPlanCorpus:
    """Deterministic document retriever used by the quota-safe evaluator."""

    def __init__(self, documents_dir: str | Path | None = None):
        self.documents_dir = Path(documents_dir or BACKEND_ROOT / "plan_docs")
        self._chunks: dict[str, list[EvaluationHit]] = {}
        self._load_documents()

    @staticmethod
    def _metadata(markdown: str, label: str) -> str:
        match = re.search(
            rf"(?im)^-\s*{re.escape(label)}:\s*`?([^`\n]+?)`?\s*$",
            markdown,
        )
        if not match:
            raise ValueError(f"Plan document is missing metadata: {label}")
        return match.group(1).strip()

    def _load_documents(self) -> None:
        paths = sorted(self.documents_dir.glob("*.md"))
        if not paths:
            raise ValueError(f"No plan documents found in {self.documents_dir}")
        for path in paths:
            markdown = path.read_text(encoding="utf-8")
            plan_code = self._metadata(markdown, "Plan code")
            plan_name = self._metadata(markdown, "Plan name")
            self._chunks[plan_code] = [
                EvaluationHit(
                    plan_code=plan_code,
                    section_title=chunk.section_title or "Document Preamble",
                    subsection_title=chunk.subsection_title,
                    content=chunk.content,
                    score=0.0,
                )
                for chunk in chunk_markdown(
                    markdown,
                    plan_name=plan_name,
                    plan_code=plan_code,
                    max_tokens=240,
                    overlap_tokens=30,
                )
            ]

    @property
    def plan_codes(self) -> tuple[str, ...]:
        return tuple(sorted(self._chunks))

    def retrieve(self, plan_code: str, query: str) -> RetrievalObservation:
        started = time.perf_counter()
        if plan_code not in self._chunks:
            raise ValueError(f"Unknown evaluation plan_code: {plan_code}")
        query_terms = _tokens(query)
        normalized_query = " ".join(query.casefold().split())
        scored: list[EvaluationHit] = []
        for chunk in self._chunks[plan_code]:
            section = chunk.section_title
            searchable = f"{section} {chunk.subsection_title or ''} {chunk.content}".casefold()
            matched_terms = sum(term in searchable for term in query_terms)
            if not matched_terms:
                continue
            section_matches = sum(term in section.casefold() for term in query_terms)
            score = matched_terms / max(len(set(query_terms)), 1)
            score += 0.15 * section_matches
            if normalized_query and normalized_query in searchable:
                score += 0.25
            scored.append(
                EvaluationHit(
                    plan_code=chunk.plan_code,
                    section_title=chunk.section_title,
                    subsection_title=chunk.subsection_title,
                    content=chunk.content,
                    score=round(score, 6),
                )
            )
        scored.sort(key=lambda item: (-item.score, item.section_title, item.content))
        hits = scored[:6]
        retrieval_ms = (time.perf_counter() - started) * 1000.0
        return RetrievalObservation(
            hits=hits,
            confidence=round(min(hits[0].score, 1.0), 4) if hits else 0.0,
            embedding_ms=0.0,
            retrieval_ms=round(retrieval_ms, 4),
            total_ms=round(retrieval_ms, 4),
        )


class LivePlanRetriever:
    """Opt-in adapter for real plan-scoped retrieval using session identity."""

    def __init__(self, session_by_plan: Mapping[str, str]):
        self.session_by_plan = dict(session_by_plan)

    def retrieve(self, plan_code: str, query: str) -> RetrievalObservation:
        session_id = self.session_by_plan.get(plan_code)
        if not session_id:
            raise ValueError(
                f"Live evaluation needs an authenticated session for {plan_code}"
            )
        from .retriever import retrieve_plan_context

        started = time.perf_counter()
        result = retrieve_plan_context(session_id=session_id, query=query, top_k=6)
        total_ms = (time.perf_counter() - started) * 1000.0
        hits = [
            EvaluationHit(
                plan_code=chunk.plan_code,
                section_title=chunk.section_title or "Document Preamble",
                subsection_title=chunk.subsection_title,
                content=chunk.content,
                score=float(chunk.fused_score),
            )
            for chunk in result.chunks
        ]
        return RetrievalObservation(
            hits=hits,
            confidence=float(result.confidence),
            embedding_ms=float(result.timings_ms.get("embedding_ms", 0.0)),
            retrieval_ms=float(result.timings_ms.get("search_ms", 0.0)),
            total_ms=round(total_ms, 2),
        )


Retriever = Callable[[str, str], RetrievalObservation]


def _evaluate_case(case: Mapping[str, Any], retriever: Retriever) -> dict[str, Any]:
    started = time.perf_counter()
    expected_sections = [str(value) for value in case.get("expected_sections", [])]
    expected_facts = [str(value) for value in case.get("expected_facts", [])]
    forbidden_plans = {str(value) for value in case.get("forbidden_plan_codes", [])}
    forbidden_facts = [str(value) for value in case.get("forbidden_facts", [])]
    try:
        observation = retriever(str(case["plan_code"]), str(case["question"]))
    except Exception as exc:
        return {
            "id": case["id"],
            "category": case.get("category", "uncategorized"),
            "passed": False,
            "error": str(exc),
            "latency_ms": round((time.perf_counter() - started) * 1000.0, 2),
        }

    top4 = observation.hits[:4]
    top6 = observation.hits[:6]
    top4_sections = [hit.section_title for hit in top4]
    top6_sections = [hit.section_title for hit in top6]
    top6_text = "\n".join(hit.content for hit in top6)

    def section_recall(section_names: list[str]) -> float | None:
        if not expected_sections:
            return None
        matched = sum(
            any(_section_matches(expected, actual) for actual in section_names)
            for expected in expected_sections
        )
        return round(matched / len(expected_sections), 4)

    recall4 = section_recall(top4_sections)
    recall6 = section_recall(top6_sections)
    facts_ok = all(_contains_fact(top6_text, fact) for fact in expected_facts)
    wrong_plan = any(hit.plan_code != str(case["plan_code"]) for hit in observation.hits)
    forbidden_plan_hit = any(hit.plan_code in forbidden_plans for hit in observation.hits)
    forbidden_fact_hit = any(_contains_fact(top6_text, fact) for fact in forbidden_facts)
    abstained = (
        not observation.hits
        or observation.confidence <= NO_ANSWER_CONFIDENCE_THRESHOLD
    )
    no_answer_ok = not bool(case.get("no_answer")) or abstained
    sections_ok = recall4 is None or recall4 == 1.0
    passed = (
        not wrong_plan
        and not forbidden_plan_hit
        and not forbidden_fact_hit
        and facts_ok
        and sections_ok
        and no_answer_ok
    )
    return {
        "id": case["id"],
        "category": case.get("category", "uncategorized"),
        "plan_code": case["plan_code"],
        "passed": passed,
        "no_answer": bool(case.get("no_answer")),
        "abstained": abstained,
        "section_recall_at_4": recall4,
        "section_recall_at_6": recall6,
        "expected_facts_found": facts_ok,
        "wrong_plan": wrong_plan,
        "forbidden_plan_hit": forbidden_plan_hit,
        "forbidden_fact_hit": forbidden_fact_hit,
        "confidence": round(observation.confidence, 4),
        "hit_sections_at_4": top4_sections,
        "hit_sections_at_6": top6_sections,
        "hit_count": len(observation.hits),
        "embedding_ms": round(observation.embedding_ms, 2),
        "retrieval_ms": round(observation.retrieval_ms, 2),
        "total_ms": round(observation.total_ms, 2),
    }


def _grounding_contract(cases: list[Mapping[str, Any]]) -> dict[str, Any]:
    conflict_cases = [case for case in cases if case.get("structured_facts")]
    checks = {
        "structured_facts_precedence_rule_present":
        "STRUCTURED FACTS are authoritative" in EVIDENCE_RULES,
        "plan_context_is_explanatory_only":
        "PLAN CONTEXT is authoritative" in EVIDENCE_RULES,
        "no_invention_rule_present": "Never invent a value" in EVIDENCE_RULES,
        "short_voice_reply_rule_present": "1–2 short sentences" in EVIDENCE_RULES
        or "1-2 short sentences" in EVIDENCE_RULES,
    }
    return {
        "conflict_case_count": len(conflict_cases),
        "contract_checks": checks,
        "contract_passed": all(checks.values()),
        "interpretation": (
            "This is a prompt-contract check; final model answer grounding "
            "requires live answer evaluation."
        ),
    }


def evaluate_cases(
    cases: list[dict[str, Any]],
    retriever: Retriever,
    *,
    mode: str,
) -> dict[str, Any]:
    results = [_evaluate_case(case, retriever) for case in cases]
    section_cases = [item for item in results if item.get("section_recall_at_4") is not None]
    no_answer_cases = [item for item in results if item.get("no_answer")]
    grounding_cases = [item for item in results if item.get("expected_facts_found") is not None]
    wrong_plan_count = sum(bool(item.get("wrong_plan")) for item in results)
    passed_count = sum(bool(item.get("passed")) for item in results)

    section_recall4_values = [item["section_recall_at_4"] for item in section_cases]
    section_recall6_values = [item["section_recall_at_6"] for item in section_cases]
    section_hit_values = [value == 1.0 for value in section_recall4_values]
    no_answer_precision = (
        sum(bool(item.get("abstained")) for item in no_answer_cases) / len(no_answer_cases)
        if no_answer_cases
        else None
    )
    grounding_proxy_rate = (
        sum(bool(item.get("expected_facts_found")) for item in grounding_cases)
        / len(grounding_cases)
        if grounding_cases
        else None
    )
    metrics = {
        "recall_at_4": round(statistics.mean(section_recall4_values), 4)
        if section_recall4_values
        else None,
        "recall_at_6": round(statistics.mean(section_recall6_values), 4)
        if section_recall6_values
        else None,
        "expected_section_hit_rate_at_4": round(statistics.mean(section_hit_values), 4)
        if section_hit_values
        else None,
        "wrong_plan_retrieval_rate": round(wrong_plan_count / len(results), 4)
        if results
        else 0.0,
        "no_answer_precision": round(no_answer_precision, 4)
        if no_answer_precision is not None
        else None,
        "grounding_proxy_rate": round(grounding_proxy_rate, 4)
        if grounding_proxy_rate is not None
        else None,
        "embedding_latency": _distribution(item["embedding_ms"] for item in results),
        "retrieval_latency": _distribution(item["retrieval_ms"] for item in results),
        "rag_total_latency": _distribution(item["total_ms"] for item in results),
    }
    targets = {
        "recall_at_4": 0.90,
        "wrong_plan_retrieval_rate": 0.0,
    }
    target_status = {
        "recall_at_4": metrics["recall_at_4"] is not None
        and metrics["recall_at_4"] >= targets["recall_at_4"],
        "wrong_plan_retrieval_rate": metrics["wrong_plan_retrieval_rate"]
        == targets["wrong_plan_retrieval_rate"],
    }
    return {
        "suite": "uhc-phase10-rag-evals",
        "mode": mode,
        "case_count": len(results),
        "passed": passed_count,
        "failed": len(results) - passed_count,
        "pass_rate": round(passed_count / len(results), 4) if results else 0.0,
        "metrics": metrics,
        "targets": targets,
        "target_status": target_status,
        "grounding": _grounding_contract(cases),
        "limitations": (
            [
                "Offline mode measures deterministic lexical retrieval, not provider embedding latency.",
                "Grounding is a retrieval and prompt-contract proxy; live model answer review is separate.",
            ]
            if mode == "offline"
            else [
                "Live top-k is limited by the configured final chunk budget.",
                "Final model answer grounding still requires answer-level review.",
            ]
        ),
        "results": results,
    }


def _session_map(values: list[str]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for value in values:
        if "=" not in value:
            raise ValueError("--session must use PLAN_CODE=SESSION_ID")
        plan_code, session_id = value.split("=", 1)
        if not plan_code.strip() or not session_id.strip():
            raise ValueError("--session must use PLAN_CODE=SESSION_ID")
        mapping[plan_code.strip()] = session_id.strip()
    return mapping


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Phase 10 RAG evaluations.")
    parser.add_argument("--mode", choices=("offline", "live"), default="offline")
    parser.add_argument("--cases", default=str(DEFAULT_CASES_PATH))
    parser.add_argument("--report", default=str(DEFAULT_REPORT_PATH))
    parser.add_argument(
        "--session",
        action="append",
        default=[],
        help="Live authenticated mapping: PLAN_CODE=SESSION_ID; repeat per plan.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        cases = load_cases(args.cases)
        if args.mode == "offline":
            corpus = LocalPlanCorpus()
            retriever = corpus.retrieve
        else:
            retriever = LivePlanRetriever(_session_map(args.session)).retrieve
        report = evaluate_cases(cases, retriever, mode=args.mode)
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    except (OSError, ValueError) as exc:
        print(f"Phase 10 evaluation failed: {exc}", file=sys.stderr)
        return 1

    print(
        json.dumps(
            {
                "suite": report["suite"],
                "mode": report["mode"],
                "case_count": report["case_count"],
                "passed": report["passed"],
                "failed": report["failed"],
                "metrics": report["metrics"],
                "target_status": report["target_status"],
                "report": str(Path(args.report)),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0 if report["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "DEFAULT_CASES_PATH",
    "DEFAULT_REPORT_PATH",
    "EvaluationHit",
    "LivePlanRetriever",
    "LocalPlanCorpus",
    "RetrievalObservation",
    "evaluate_cases",
    "load_cases",
]
