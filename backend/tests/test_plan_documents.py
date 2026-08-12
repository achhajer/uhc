"""Phase 3 synthetic plan-document checks.

These tests validate document coverage and alignment with the structured demo
values. They intentionally do not ingest or retrieve the documents; those are
later PRD phases.
"""

from __future__ import annotations

import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "plan_docs"

REQUIRED_FILES = {
    "choice_plus_bronze_2026.md": {
        "plan_name": "UHC Choice Plus Bronze",
        "plan_code": "UHC-CHOICE-BRONZE-2026-AZ",
        "deductible": "$4,000",
        "oop_max": "$8,000",
        "specialist_copay": "$60",
        "pcp_copay": "$35",
        "coinsurance": "30% coinsurance",
        "therapy_visits": "15 visits per calendar year",
    },
    "choice_plus_silver_2026.md": {
        "plan_name": "UHC Choice Plus Silver",
        "plan_code": "UHC-CHOICE-SILVER-2026-AZ",
        "deductible": "$2,000",
        "oop_max": "$5,500",
        "specialist_copay": "$45",
        "pcp_copay": "$25",
        "coinsurance": "20% coinsurance",
        "therapy_visits": "20 visits per calendar year",
    },
    "navigate_gold_2026.md": {
        "plan_name": "UHC Navigate Gold",
        "plan_code": "UHC-NAV-GOLD-2026-AZ",
        "deductible": "$750",
        "oop_max": "$3,000",
        "specialist_copay": "$30",
        "pcp_copay": "$15",
        "coinsurance": "10% coinsurance",
        "therapy_visits": "30 visits per calendar year",
    },
}

REQUIRED_SECTIONS = {
    "Plan Overview",
    "Deductible",
    "Out-of-Pocket Maximum",
    "Primary Care",
    "Specialist Care",
    "Diagnostic Imaging",
    "Laboratory Services",
    "Emergency Care",
    "Urgent Care",
    "Hospitalization",
    "Outpatient Surgery",
    "Physical Therapy",
    "Rehabilitation",
    "Mental Health",
    "Preventive Services",
    "Prior Authorization",
    "Referral Requirements",
    "Network Requirements",
    "Out-of-Network Rules",
    "Site-of-Service Requirements",
    "Benefit Limits",
    "Exclusions",
    "Claims",
    "Appeals",
    "Definitions",
}


def _headings(document: str) -> set[str]:
    return {
        match.group(1).strip()
        for match in re.finditer(r"^##\s+(.+?)\s*$", document, flags=re.MULTILINE)
    }


def test_all_required_synthetic_plan_documents_exist():
    assert set(path.name for path in DOCS.glob("*.md")) == set(REQUIRED_FILES)


def test_documents_have_required_sections_and_metadata():
    for filename, expected in REQUIRED_FILES.items():
        document = (DOCS / filename).read_text(encoding="utf-8")
        assert "Synthetic/demo plan document" in document
        assert expected["plan_name"] in document
        assert f"Plan code: `{expected['plan_code']}`" in document
        assert "Plan year: 2026" in document
        assert "Effective date: 2026-01-01" in document
        assert REQUIRED_SECTIONS.issubset(_headings(document))


def test_documents_match_structured_financial_and_limit_facts():
    for filename, expected in REQUIRED_FILES.items():
        document = (DOCS / filename).read_text(encoding="utf-8")
        assert f"Individual annual deductible: **{expected['deductible']}**" in document
        assert f"Individual annual out-of-pocket maximum: **{expected['oop_max']}**" in document
        assert f"Demonstration specialist copay: **{expected['specialist_copay']}**" in document
        assert f"Demonstration primary-care copay: **{expected['pcp_copay']}**" in document
        assert expected["coinsurance"] in document
        assert expected["therapy_visits"] in document
        assert "CPT-73721" in document
        assert "prior authorization required" in document
        assert "CPT-96127" in document
        assert "$0 copay" in document


def test_documents_are_plan_level_and_contain_no_member_identifiers():
    for path in DOCS.glob("*.md"):
        document = path.read_text(encoding="utf-8")
        assert "no member information" in document.lower()
        assert "@" not in document
        assert "last4_ssn" not in document.lower()
        assert "birth_year" not in document.lower()


def run_all() -> int:
    tests = [
        test_all_required_synthetic_plan_documents_exist,
        test_documents_have_required_sections_and_metadata,
        test_documents_match_structured_financial_and_limit_facts,
        test_documents_are_plan_level_and_contain_no_member_identifiers,
    ]
    failures = 0
    for test in tests:
        try:
            test()
        except AssertionError as exc:
            failures += 1
            print(f"[FAIL] {test.__name__}: {exc}")
        else:
            print(f"[PASS] {test.__name__}")
    print(f"{len(tests) - failures} passed | {failures} failed | {len(tests)} total")
    return failures


if __name__ == "__main__":
    raise SystemExit(run_all())
