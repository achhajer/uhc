"""Deterministic matching for an explicit provider choice.

Provider search results are options, not authorization to select the first
provider. This module only returns a provider when the member names one or
clearly chooses an ordinal option.
"""

from __future__ import annotations

import re
from typing import Any, Mapping


_ORDINALS = {
    "first": 1,
    "one": 1,
    "second": 2,
    "two": 2,
    "third": 3,
    "three": 3,
    "fourth": 4,
    "four": 4,
    "fifth": 5,
    "five": 5,
}


def normalize_provider_text(value: str | None) -> str:
    """Normalize speech/typed text for conservative provider matching."""
    normalized = (value or "").lower().replace("\u2019", "'")
    normalized = re.sub(r"[^a-z0-9 ]", " ", normalized)
    return re.sub(r"\s+", " ", normalized).strip()


def _name_without_title(name: str) -> str:
    return re.sub(r"^(?:dr|doctor)\s+", "", normalize_provider_text(name))


def _ordinal_choice(text: str) -> int | None:
    normalized = normalize_provider_text(text)
    patterns = (
        r"\b(?:number|option|choice|provider|doctor)\s+(\d+)\b",
        r"\b(?:number|option|choice|provider|doctor)\s+(first|one|second|two|third|three|fourth|four|fifth|five)\b",
        r"\b(first|one|second|two|third|three|fourth|four|fifth|five)\s+(?:one|provider|doctor)\b",
        r"\b(first|one|second|two|third|three|fourth|four|fifth|five)\s+optum\s+(?:one|provider|doctor)\b",
        r"^(?:the\s+)?(first|one|second|two|third|three|fourth|four|fifth|five)(?:\s+one)?$",
    )
    for pattern in patterns:
        match = re.search(pattern, normalized)
        if not match:
            continue
        value = match.group(1)
        return int(value) if value.isdigit() else _ORDINALS[value]
    return None


def resolve_provider_choice(
    text: str,
    providers: list[Mapping[str, Any]] | tuple[Mapping[str, Any], ...],
) -> dict[str, Any] | None:
    """Return one provider only for a unique explicit name or ordinal choice."""
    if not providers:
        return None

    normalized_text = normalize_provider_text(text)
    if not normalized_text:
        return None

    # The seeded provider search is ordered Optum-first, but honor the spoken
    # qualifier explicitly as well so this remains correct for any provider
    # ordering returned by a future database query.
    if re.search(
        r"\b(?:first|earliest)\s+optum\s+(?:one|provider|doctor)\b",
        normalized_text,
    ):
        optum_matches = [
            provider for provider in providers if provider.get("is_optum") is True
        ]
        if optum_matches:
            return dict(optum_matches[0])

    name_matches = []
    for provider in providers:
        name = str(provider.get("name") or "")
        normalized_name = _name_without_title(name)
        if normalized_name and normalized_name in normalized_text:
            name_matches.append(provider)

    if len(name_matches) == 1:
        return dict(name_matches[0])

    # A unique last name is useful for speech recognition, but never accept a
    # last name that could refer to more than one listed provider.
    last_name_matches = []
    for provider in providers:
        name_parts = _name_without_title(str(provider.get("name") or "")).split()
        if name_parts and re.search(rf"\b{re.escape(name_parts[-1])}\b", normalized_text):
            last_name_matches.append(provider)
    if len(last_name_matches) == 1:
        return dict(last_name_matches[0])

    ordinal = _ordinal_choice(normalized_text)
    if ordinal is not None and 1 <= ordinal <= len(providers):
        return dict(providers[ordinal - 1])
    return None


def mentions_provider_choice(text: str) -> bool:
    """Return whether a turn is trying to advance the provider-selection step."""
    normalized = normalize_provider_text(text)
    return bool(
        re.search(
            r"\b(?:which one|which doctor|which provider|book with|schedule with|"
            r"the first|the second|the third|number \d+|option \d+|choice \d+)\b",
            normalized,
        )
    )
