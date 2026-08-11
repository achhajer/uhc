# -*- coding: utf-8 -*-
"""
tts.py -- Google Cloud Text-to-Speech REST client for the Benefits & Coverage Voice Agent.

Uses the Cloud TTS REST API with a plain API key (no service account / JSON credentials).
Returns raw MP3 bytes so the caller can base64-encode and send to the frontend.

Environment variable required:
    GOOGLE_TTS_API_KEY  -- API key restricted to the Cloud Text-to-Speech API
"""

from __future__ import annotations

import base64
import os
import logging

import requests

log = logging.getLogger("uhc_agent")

_TTS_ENDPOINT = "https://texttospeech.googleapis.com/v1/text:synthesize"

# Voice confirmed working via Postman — do not change without re-testing.
_VOICE_CONFIG = {
    "languageCode": "en-US",
    "name": "en-US-Chirp3-HD-Sulafat",
}


def synthesize_speech(text: str) -> bytes | None:
    """
    Send text to Google Cloud TTS and return raw MP3 bytes.

    Returns None on any failure (network error, non-200 response, missing field)
    so the caller can fall back to browser TTS gracefully.

    Args:
        text: Plain text string to synthesize. Must not be empty.
    """
    if not text or not text.strip():
        return None

    api_key = os.environ.get("GOOGLE_TTS_API_KEY", "")
    if not api_key:
        log.warning("GOOGLE_TTS_API_KEY is not set — skipping Cloud TTS, browser TTS will be used.")
        return None

    payload = {
        "input": {"text": text},
        "voice": _VOICE_CONFIG,
        "audioConfig": {"audioEncoding": "MP3"},
    }

    try:
        response = requests.post(
            _TTS_ENDPOINT,
            params={"key": api_key},
            json=payload,
            timeout=10,
        )

        if response.status_code != 200:
            log.error(
                "Google TTS API returned %d: %s",
                response.status_code,
                response.text[:300],
            )
            return None

        data = response.json()
        audio_b64 = data.get("audioContent")
        if not audio_b64:
            log.error("Google TTS response missing 'audioContent' field: %s", str(data)[:300])
            return None

        return base64.b64decode(audio_b64)

    except Exception as exc:
        log.error("Google TTS request failed: %s", exc)
        return None
