"""Section-aware Markdown chunking for plan documents."""

from __future__ import annotations

import re
from dataclasses import dataclass


_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_TOKEN_RE = re.compile(r"\w+|[^\w\s]", flags=re.UNICODE)
_TABLE_SEPARATOR_RE = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*$")


@dataclass(frozen=True)
class MarkdownSection:
    section_title: str
    subsection_title: str | None
    content: str


@dataclass(frozen=True)
class DocumentChunk:
    chunk_index: int
    section_title: str | None
    subsection_title: str | None
    content: str
    embedding_text: str
    token_count: int


def estimate_token_count(text: str) -> int:
    """Estimate tokens without adding a tokenizer dependency to ingestion."""
    return len(_TOKEN_RE.findall(text or ""))


def _split_table_row(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    return [cell.strip() for cell in stripped.split("|")]


def normalize_markdown_tables(lines: list[str]) -> list[str]:
    """Convert Markdown tables into retrieval-friendly field statements."""
    output: list[str] = []
    index = 0
    while index < len(lines):
        if (
            index + 1 < len(lines)
            and "|" in lines[index]
            and _TABLE_SEPARATOR_RE.match(lines[index + 1])
        ):
            headers = _split_table_row(lines[index])
            index += 2
            rows: list[str] = []
            while index < len(lines) and "|" in lines[index] and lines[index].strip():
                values = _split_table_row(lines[index])
                statements = [
                    f"{header}: {value}"
                    for header, value in zip(headers, values)
                    if header and value
                ]
                if statements:
                    rows.append("\n".join(statements))
                index += 1
            if rows:
                output.extend(rows)
                output.append("")
            continue
        output.append(lines[index])
        index += 1
    return output


def _clean_lines(lines: list[str]) -> str:
    cleaned: list[str] = []
    for line in normalize_markdown_tables(lines):
        stripped = line.strip()
        if stripped.startswith(">"):
            stripped = stripped[1:].strip()
        cleaned.append(stripped)
    while cleaned and not cleaned[0]:
        cleaned.pop(0)
    while cleaned and not cleaned[-1]:
        cleaned.pop()
    return "\n".join(cleaned)


def parse_markdown_sections(markdown: str) -> list[MarkdownSection]:
    """Parse headings while retaining the nearest h2/h3 section context."""
    sections: list[MarkdownSection] = []
    lines = markdown.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    current_level = 0
    current_title = "Document Preamble"
    current_section = "Document Preamble"
    current_subsection: str | None = None
    buffer: list[str] = []

    def flush() -> None:
        nonlocal buffer
        content = _clean_lines(buffer)
        if content:
            sections.append(
                MarkdownSection(
                    section_title=current_section,
                    subsection_title=current_subsection,
                    content=content,
                )
            )
        buffer = []

    for line in lines:
        match = _HEADING_RE.match(line.strip())
        if not match:
            buffer.append(line)
            continue

        flush()
        level = len(match.group(1))
        heading = match.group(2).strip()
        current_level = level
        current_title = heading
        if level <= 1:
            current_section = heading
            current_subsection = None
        elif level == 2:
            current_section = heading
            current_subsection = None
        else:
            current_subsection = heading
        if level > 2 and current_section == "Document Preamble":
            current_section = current_title

    flush()
    return sections


def _tail_overlap(text: str, overlap_tokens: int) -> str:
    tokens = text.split()
    if overlap_tokens <= 0 or len(tokens) <= overlap_tokens:
        return text
    return " ".join(tokens[-overlap_tokens:])


def _split_section_content(
    content: str,
    max_tokens: int,
    overlap_tokens: int,
) -> list[str]:
    paragraphs = [
        part.strip() for part in re.split(r"\n\s*\n", content) if part.strip()
    ]
    units: list[str] = []
    for paragraph in paragraphs:
        if estimate_token_count(paragraph) <= max_tokens:
            units.append(paragraph)
            continue

        words = paragraph.split()
        start = 0
        while start < len(words):
            end = min(len(words), start + max_tokens)
            while end > start + 1 and estimate_token_count(
                " ".join(words[start:end])
            ) > max_tokens:
                end -= 1
            units.append(" ".join(words[start:end]).strip())
            if end >= len(words):
                break
            start = max(start + 1, end - overlap_tokens)

    chunks: list[str] = []
    current = ""
    for unit in units:
        candidate = f"{current}\n\n{unit}".strip() if current else unit
        if current and estimate_token_count(candidate) > max_tokens:
            chunks.append(current.strip())
            overlap = _tail_overlap(current, overlap_tokens)
            overlap_words = overlap.split()
            while overlap_words and estimate_token_count(
                f"{' '.join(overlap_words)} {unit}"
            ) > max_tokens:
                overlap_words.pop(0)
            current = f"{' '.join(overlap_words)} {unit}".strip()
        else:
            current = candidate
    if current:
        chunks.append(current.strip())
    return chunks


def build_embedding_text(
    *,
    plan_name: str,
    plan_code: str,
    section_title: str | None,
    subsection_title: str | None,
    content: str,
) -> str:
    context = [f"Plan: {plan_name}", f"Plan code: {plan_code}"]
    if section_title:
        context.append(f"Section: {section_title}")
    if subsection_title:
        context.append(f"Subsection: {subsection_title}")
    return "\n".join(context) + f"\n\n{content.strip()}"


def chunk_markdown(
    markdown: str,
    *,
    plan_name: str,
    plan_code: str,
    max_tokens: int = 600,
    overlap_tokens: int = 75,
) -> list[DocumentChunk]:
    """Create chunks that retain section context and deterministic ordering."""
    if max_tokens <= overlap_tokens:
        raise ValueError("max_tokens must be greater than overlap_tokens")

    chunks: list[DocumentChunk] = []
    for section in parse_markdown_sections(markdown):
        pieces = _split_section_content(section.content, max_tokens, overlap_tokens)
        for piece in pieces:
            embedding_text = build_embedding_text(
                plan_name=plan_name,
                plan_code=plan_code,
                section_title=section.section_title,
                subsection_title=section.subsection_title,
                content=piece,
            )
            chunks.append(
                DocumentChunk(
                    chunk_index=len(chunks),
                    section_title=section.section_title,
                    subsection_title=section.subsection_title,
                    content=piece,
                    embedding_text=embedding_text,
                    token_count=estimate_token_count(piece),
                )
            )
    return chunks
