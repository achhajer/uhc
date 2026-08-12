# -*- coding: utf-8 -*-
"""
tts.py -- Google Cloud Text-to-Speech REST client for the Benefits & Coverage Voice Agent.

Uses the Cloud TTS REST API with a plain API key (no service account / JSON
credentials).  Responses are raw MP3 bytes so callers can base64-encode them
for the frontend.

The small in-process cache below is deliberately allow-listed.  Only exact
static prompts may be cached; member names, verification values, medical
details, and coverage results never enter the cache.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import re
from contextvars import ContextVar
from threading import RLock
from time import perf_counter

import requests

log = logging.getLogger("uhc_agent")

_TTS_ENDPOINT = "https://texttospeech.googleapis.com/v1/text:synthesize"

# Voice confirmed working via Postman -- do not change without re-testing.
TTS_LANGUAGE_CODE = "en-US"
TTS_VOICE_NAME = "en-US-Chirp3-HD-Sulafat"
TTS_AUDIO_ENCODING = "MP3"
_VOICE_CONFIG = {
    "languageCode": TTS_LANGUAGE_CODE,
    "name": TTS_VOICE_NAME,
}
_AUDIO_CONFIG = {
    "audioEncoding": TTS_AUDIO_ENCODING,
}

# These are response templates, not user inputs.  Keep this list exact and
# finite so a personalized response can never be cached accidentally.
CACHEABLE_TTS_PHRASES = (
    "Hi! I can help with your benefits. Please tell me the last four digits of your SSN.",
    "Thank you. What year were you born?",
    "Before I can discuss benefits, please tell me the last 4 digits of your SSN.",
    "Please tell me the last 4 digits of your SSN first.",
    "Please tell me your four-digit birth year.",
    "I'm sorry, those details did not match your account. Please try again with your last 4 SSN digits.",
    "I couldn't verify your account after several attempts. Please contact a representative for help.",
    "Yes, your membership is verified. How can I help with your benefits?",
)


def _normalize_cache_text(text: str) -> str:
    """Normalize only for allow-list matching and stable cache keys."""
    normalized = (text or "").replace("\u2018", "'").replace("\u2019", "'")
    normalized = re.sub(r"[^a-zA-Z0-9' ]", " ", normalized.casefold())
    return re.sub(r"\s+", " ", normalized).strip()


_CACHEABLE_NORMALIZED_PHRASES = frozenset(
    _normalize_cache_text(phrase) for phrase in CACHEABLE_TTS_PHRASES
)

# The cache is process-local and contains only static Google-generated audio.
# A lock makes hit/miss behavior safe when several voice turns arrive together.
_TTS_CACHE: dict[str, bytes] = {}
_TTS_CACHE_LOCK = RLock()

_DEFAULT_METRICS = {
    "tts_lookup_ms": 0.0,
    "tts_api_ms": 0.0,
    "tts_ms": 0.0,
    "cache_hit": False,
    "cacheable": False,
    "external_api_calls": 0,
    "cache_key": None,
    "recorded": False,
}
_last_tts_metrics: ContextVar[dict | None] = ContextVar(
    "last_tts_metrics",
    default=None,
)


def reset_last_tts_metrics() -> None:
    """Reset request-local metrics before a caller invokes the client."""
    _last_tts_metrics.set(dict(_DEFAULT_METRICS))


def get_last_tts_metrics() -> dict:
    """Return metrics for the most recent synthesis call in this context."""
    metrics = _last_tts_metrics.get()
    return dict(metrics or _DEFAULT_METRICS)


def clear_tts_cache() -> None:
    """Clear static audio and request-local metrics; intended for tests/admins."""
    with _TTS_CACHE_LOCK:
        _TTS_CACHE.clear()
    reset_last_tts_metrics()


def is_cacheable_tts_text(text: str) -> bool:
    """Return whether text is one of the approved static response templates."""
    return _normalize_cache_text(text) in _CACHEABLE_NORMALIZED_PHRASES


def tts_cache_key(text: str) -> str:
    """Build a stable key from all output-relevant Google TTS configuration."""
    key_material = {
        "language_code": TTS_LANGUAGE_CODE,
        "voice_name": TTS_VOICE_NAME,
        "text": _normalize_cache_text(text),
        "audio_encoding": TTS_AUDIO_ENCODING,
        "voice_config": _VOICE_CONFIG,
        "audio_config": _AUDIO_CONFIG,
    }
    serialized = json.dumps(key_material, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _record_metrics(**updates: object) -> None:
    metrics = dict(_DEFAULT_METRICS)
    metrics.update(updates)
    metrics["recorded"] = True
    _last_tts_metrics.set(metrics)


def synthesize_speech(text: str) -> bytes | None:
    """
    Send text to Google Cloud TTS and return raw MP3 bytes.

    Approved static prompts use the server-side cache after their first
    successful Google synthesis.  All other text still uses Google TTS but is
    intentionally not cached.

    Returns None on any failure (network error, non-200 response, missing
    field, or missing API key), allowing the existing caller-level error path
    to report that Google TTS was unavailable.
    """
    started = perf_counter()
    if not text or not text.strip():
        _record_metrics(tts_ms=0.0)
        return None

    normalized_text = _normalize_cache_text(text)
    cacheable = normalized_text in _CACHEABLE_NORMALIZED_PHRASES
    cache_key = tts_cache_key(text) if cacheable else None
    lookup_ms = (perf_counter() - started) * 1000.0

    if cacheable:
        with _TTS_CACHE_LOCK:
            cached_audio = _TTS_CACHE.get(cache_key)
        if cached_audio is not None:
            _record_metrics(
                tts_lookup_ms=lookup_ms,
                tts_api_ms=0.0,
                tts_ms=(perf_counter() - started) * 1000.0,
                cache_hit=True,
                cacheable=True,
                external_api_calls=0,
                cache_key=cache_key,
            )
            return cached_audio

    api_key = os.environ.get("GOOGLE_TTS_API_KEY", "")
    if not api_key:
        log.warning(
            "GOOGLE_TTS_API_KEY is not set -- Google Cloud TTS is unavailable."
        )
        _record_metrics(
            tts_lookup_ms=lookup_ms,
            tts_api_ms=0.0,
            tts_ms=(perf_counter() - started) * 1000.0,
            cacheable=cacheable,
            cache_key=cache_key,
        )
        return None

    payload = {
        "input": {"text": text},
        "voice": _VOICE_CONFIG,
        "audioConfig": _AUDIO_CONFIG,
    }
    api_started = perf_counter()
    try:
        response = requests.post(
            _TTS_ENDPOINT,
            params={"key": api_key},
            json=payload,
            timeout=10,
        )
        api_ms = (perf_counter() - api_started) * 1000.0

        if response.status_code != 200:
            log.error(
                "Google TTS API returned %d: %s",
                response.status_code,
                response.text[:300],
            )
            _record_metrics(
                tts_lookup_ms=lookup_ms,
                tts_api_ms=api_ms,
                tts_ms=(perf_counter() - started) * 1000.0,
                cacheable=cacheable,
                external_api_calls=1,
                cache_key=cache_key,
            )
            return None

        data = response.json()
        audio_b64 = data.get("audioContent")
        if not audio_b64:
            log.error(
                "Google TTS response missing 'audioContent' field: %s",
                str(data)[:300],
            )
            _record_metrics(
                tts_lookup_ms=lookup_ms,
                tts_api_ms=api_ms,
                tts_ms=(perf_counter() - started) * 1000.0,
                cacheable=cacheable,
                external_api_calls=1,
                cache_key=cache_key,
            )
            return None

        audio = base64.b64decode(audio_b64)
        if cacheable:
            with _TTS_CACHE_LOCK:
                _TTS_CACHE[cache_key] = audio
        _record_metrics(
            tts_lookup_ms=lookup_ms,
            tts_api_ms=api_ms,
            tts_ms=(perf_counter() - started) * 1000.0,
            cache_hit=False,
            cacheable=cacheable,
            external_api_calls=1,
            cache_key=cache_key,
        )
        return audio

    except Exception as exc:
        api_ms = (perf_counter() - api_started) * 1000.0
        log.error("Google TTS request failed: %s", exc)
        _record_metrics(
            tts_lookup_ms=lookup_ms,
            tts_api_ms=api_ms,
            tts_ms=(perf_counter() - started) * 1000.0,
            cacheable=cacheable,
            external_api_calls=1,
            cache_key=cache_key,
        )
        return None
