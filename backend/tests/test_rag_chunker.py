"""Phase 4 section-aware chunking tests."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag.chunker import (  # noqa: E402
    chunk_markdown,
    normalize_markdown_tables,
    parse_markdown_sections,
)


def test_plan_documents_are_chunked_with_section_context():
    document = (
        Path(__file__).resolve().parents[1]
        / "plan_docs"
        / "navigate_gold_2026.md"
    ).read_text(encoding="utf-8")
    chunks = chunk_markdown(
        document,
        plan_name="UHC Navigate Gold",
        plan_code="UHC-NAV-GOLD-2026-AZ",
    )

    assert len(chunks) >= 20
    assert all(chunk.content.strip() for chunk in chunks)
    assert all(chunk.embedding_text.startswith("Plan: UHC Navigate Gold") for chunk in chunks)
    assert all("Plan code: UHC-NAV-GOLD-2026-AZ" in chunk.embedding_text for chunk in chunks)
    assert {chunk.section_title for chunk in chunks} >= {
        "Diagnostic Imaging",
        "Physical Therapy",
        "Prior Authorization",
        "Definitions",
    }
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))


def test_long_section_is_split_by_estimated_tokens_with_overlap():
    paragraphs = "\n\n".join(
        f"Paragraph {index}: " + "important benefit wording " * 30
        for index in range(8)
    )
    markdown = f"# Demo Plan\n\n## Physical Therapy\n\n{paragraphs}"
    chunks = chunk_markdown(
        markdown,
        plan_name="Demo Plan",
        plan_code="DEMO-2026",
        max_tokens=100,
        overlap_tokens=10,
    )

    assert len(chunks) > 2
    assert all(chunk.token_count <= 100 for chunk in chunks)
    assert all(chunk.section_title == "Physical Therapy" for chunk in chunks)
    assert any(
        set(chunks[index].content.split()[-10:])
        & set(chunks[index + 1].content.split()[:10])
        for index in range(len(chunks) - 1)
    )


def test_markdown_tables_become_field_value_statements():
    lines = [
        "| Benefit | Network | Member cost |",
        "|---|:---:|---:|",
        "| MRI | In network | 10 percent coinsurance |",
    ]
    normalized = "\n".join(normalize_markdown_tables(lines))
    assert "Benefit: MRI" in normalized
    assert "Network: In network" in normalized
    assert "Member cost: 10 percent coinsurance" in normalized
    assert "|" not in normalized


def test_parser_preserves_subsection_context():
    sections = parse_markdown_sections(
        "# Demo\n\n## Imaging\n\nGeneral text.\n\n### MRI\n\nMRI text."
    )
    assert sections[-1].section_title == "Imaging"
    assert sections[-1].subsection_title == "MRI"
    assert sections[-1].content == "MRI text."


def run_all() -> int:
    tests = [
        test_plan_documents_are_chunked_with_section_context,
        test_long_section_is_split_by_estimated_tokens_with_overlap,
        test_markdown_tables_become_field_value_statements,
        test_parser_preserves_subsection_context,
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
