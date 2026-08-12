# -*- coding: utf-8 -*-
"""
tts.py -- Google Cloud Text-to-Speech clients for the Benefits & Coverage Voice Agent.

The compatibility path uses the Cloud TTS REST API with a plain API key (no
service account / JSON credentials) and returns raw MP3 bytes.  The production
streaming path uses the official bidirectional Google Cloud client and yields
audio chunks incrementally.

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
from collections.abc import Iterable, Iterator
from contextvars import ContextVar
from dataclasses import dataclass, field
from threading import RLock
from time import perf_counter
from typing import Any, Callable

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

# The REST path above intentionally remains MP3 for compatibility with the
# existing /agent/tts endpoint.  Bidirectional Cloud TTS streaming does not
# support MP3; OGG/Opus is the best fit for this browser client because it is
# incrementally appendable by MediaSource and is natively playable in Chrome
# and Firefox.  Keep this setting configurable so a PCM/Web Audio client can
# be added without changing the Google voice or streaming abstraction.
STREAMING_TTS_MODE = "streaming"
STREAMING_AUDIO_ENCODING = "OGG_OPUS"
STREAMING_AUDIO_MIME_TYPE = 'audio/ogg; codecs="opus"'
STREAMING_TTS_TIMEOUT_SEC = 30.0
_STREAMING_CACHE_CHUNK_BYTES = 16 * 1024

# Phrase buffering is part of the Google streaming TTS contract rather than
# an LLM/provider setting.  Keep the defaults in one place and make them
# runtime-configurable so latency can be tuned without changing code.
DEFAULT_TTS_MIN_WORDS = 4
DEFAULT_TTS_MAX_WORDS = 16
DEFAULT_TTS_MAX_PHRASE_MS = 250.0


@dataclass(frozen=True)
class TTSPhraseConfig:
    """Low-latency phrase boundaries used before Google streaming TTS."""

    min_words: int = DEFAULT_TTS_MIN_WORDS
    max_words: int = DEFAULT_TTS_MAX_WORDS
    max_phrase_ms: float = DEFAULT_TTS_MAX_PHRASE_MS


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)).strip())
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, str(default)).strip())
    except (TypeError, ValueError):
        return default


def get_tts_phrase_config() -> TTSPhraseConfig:
    """Read phrase thresholds for the current process/request environment."""
    min_words = max(1, min(100, _env_int("TTS_MIN_WORDS", DEFAULT_TTS_MIN_WORDS)))
    max_words = max(
        min_words,
        min(200, _env_int("TTS_MAX_WORDS", DEFAULT_TTS_MAX_WORDS)),
    )
    max_phrase_ms = max(
        1.0,
        min(10_000.0, _env_float("TTS_MAX_PHRASE_MS", DEFAULT_TTS_MAX_PHRASE_MS)),
    )
    return TTSPhraseConfig(
        min_words=min_words,
        max_words=max_words,
        max_phrase_ms=max_phrase_ms,
    )


def get_tts_mode() -> str:
    """Return the selected Google TTS mode without caching environment state."""
    configured_mode = os.environ.get("GOOGLE_TTS_MODE", "").strip().lower()
    if not configured_mode:
        # Development keeps the legacy REST path unless the developer opts in;
        # production defaults to the low-latency streaming implementation.
        configured_mode = (
            "streaming"
            if os.environ.get("APP_ENV", "development").strip().lower() == "production"
            else "batch"
        )
    mode = configured_mode
    return mode if mode in {"batch", STREAMING_TTS_MODE} else "batch"


def get_streaming_audio_encoding() -> str:
    """Return the configured streaming encoding supported by Chirp 3 HD."""
    encoding = os.environ.get(
        "GOOGLE_TTS_STREAMING_AUDIO_ENCODING",
        STREAMING_AUDIO_ENCODING,
    ).strip().upper()
    return encoding if encoding in {"OGG_OPUS", "PCM"} else STREAMING_AUDIO_ENCODING


def get_streaming_audio_mime_type() -> str:
    """Return the browser MIME type for the selected streaming encoding."""
    if get_streaming_audio_encoding() == "PCM":
        return "audio/pcm"
    return STREAMING_AUDIO_MIME_TYPE

# The cache is process-local and contains only static Google-generated audio.
# A lock makes hit/miss behavior safe when several voice turns arrive together.
_TTS_CACHE: dict[str, bytes] = {}
_STREAMING_TTS_CACHE: dict[str, bytes] = {}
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
        _STREAMING_TTS_CACHE.clear()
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


def streaming_tts_cache_key(text: str) -> str:
    """Build a key for Google-generated streaming audio.

    The allow-list check is deliberately performed by callers before this key
    is used.  Including every output-relevant setting prevents an OGG/Opus
    response from being returned for a PCM request (or a different voice).
    """
    encoding = get_streaming_audio_encoding()
    key_material = {
        "language_code": TTS_LANGUAGE_CODE,
        "voice_name": TTS_VOICE_NAME,
        "text": _normalize_cache_text(text),
        "audio_encoding": encoding,
        "audio_mime_type": get_streaming_audio_mime_type(),
        "streaming_audio_config": {"audio_encoding": encoding},
    }
    serialized = json.dumps(key_material, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _record_metrics(**updates: object) -> None:
    metrics = dict(_DEFAULT_METRICS)
    metrics.update(updates)
    metrics["recorded"] = True
    _last_tts_metrics.set(metrics)


class GoogleStreamingTTSError(RuntimeError):
    """Raised when the Google Cloud bidirectional TTS stream fails."""


@dataclass
class StreamingTTSMetrics:
    """Per-stream timing and byte counters for the Google streaming path."""

    tts_stream_open_ms: float = 0.0
    first_tts_text_sent_ms: float = 0.0
    google_tts_first_audio_ms: float = 0.0
    first_audio_chunk_created_ms: float = 0.0
    tts_total_ms: float = 0.0
    audio_chunk_count: int = 0
    audio_bytes: int = 0
    external_api_calls: int = 0
    cache_hit: bool = False
    cacheable: bool = False
    cache_key: str | None = None
    error: str | None = None
    _stream_started_at: float = field(default=0.0, repr=False)

    def as_dict(self) -> dict[str, Any]:
        """Return only JSON-safe public metrics."""
        return {
            "tts_stream_open_ms": round(self.tts_stream_open_ms, 2),
            "first_tts_text_sent_ms": round(self.first_tts_text_sent_ms, 2),
            "google_tts_first_audio_ms": round(self.google_tts_first_audio_ms, 2),
            "first_audio_chunk_created_ms": round(
                self.first_audio_chunk_created_ms,
                2,
            ),
            "tts_total_ms": round(self.tts_total_ms, 2),
            "audio_chunk_count": self.audio_chunk_count,
            "audio_bytes": self.audio_bytes,
            "external_api_calls": self.external_api_calls,
            "cache_hit": self.cache_hit,
            "cacheable": self.cacheable,
            "cache_key": self.cache_key,
            **({"error": self.error} if self.error else {}),
        }


def _load_google_texttospeech_module() -> Any:
    """Load the official client lazily so batch-only deployments still boot."""
    try:
        from google.cloud import texttospeech
    except ImportError as exc:  # pragma: no cover - exercised in deployment
        raise GoogleStreamingTTSError(
            "google-cloud-texttospeech is required for GOOGLE_TTS_MODE=streaming."
        ) from exc
    return texttospeech


def _build_google_streaming_client(texttospeech_module: Any) -> Any:
    """Construct one reusable official Google client.

    The existing project uses a Google API key for REST TTS.  The Cloud client
    accepts that key through ClientOptions; production deployments may instead
    use Application Default Credentials or GOOGLE_APPLICATION_CREDENTIALS.
    """
    api_key = os.environ.get("GOOGLE_TTS_API_KEY", "").strip()
    if api_key:
        try:
            from google.api_core.client_options import ClientOptions

            return texttospeech_module.TextToSpeechClient(
                client_options=ClientOptions(api_key=api_key),
            )
        except ImportError:
            log.warning(
                "google-api-core ClientOptions unavailable; using default Google credentials."
            )
    return texttospeech_module.TextToSpeechClient()


class _GoogleStreamingAudioIterator(Iterator[bytes]):
    """Lazy iterator over one Google bidirectional streaming RPC."""

    def __init__(
        self,
        owner: "GoogleStreamingTTS",
        text_chunks: Iterable[str],
        *,
        cancel_event: Any | None,
        cache_text: str | None,
        timeline_started_at: float | None,
        timeout_sec: float,
    ) -> None:
        self._owner = owner
        self._text_chunks = text_chunks
        self._cancel_event = cancel_event
        self._cache_text = cache_text
        self._timeline_started_at = timeline_started_at
        self._timeout_sec = timeout_sec
        self.metrics = StreamingTTSMetrics()
        self._active_call: Any | None = None
        self._generator = self._iter_audio()

    def __iter__(self) -> "_GoogleStreamingAudioIterator":
        return self

    def __next__(self) -> bytes:
        return next(self._generator)

    def close(self) -> None:
        """Cancel the RPC and close the request/response iterator."""
        self._cancel_rpc(self._active_call)
        try:
            self._generator.close()
        except RuntimeError:
            # A generator currently yielding a chunk will finish on the next
            # iteration; cancellation is still best-effort and safe.
            pass

    def _is_cancelled(self) -> bool:
        return bool(self._cancel_event is not None and self._cancel_event.is_set())

    @staticmethod
    def _cancel_rpc(call: Any | None) -> None:
        cancel = getattr(call, "cancel", None)
        if callable(cancel):
            try:
                cancel()
            except Exception:
                log.debug("Ignoring Google TTS stream cancellation failure", exc_info=True)

    def _elapsed_from_timeline(self) -> float:
        started_at = self._timeline_started_at or self.metrics._stream_started_at
        return (perf_counter() - started_at) * 1000.0

    def _iter_cached_audio(self, audio: bytes) -> Iterator[bytes]:
        for offset in range(0, len(audio), _STREAMING_CACHE_CHUNK_BYTES):
            if self._is_cancelled():
                return
            chunk = audio[offset : offset + _STREAMING_CACHE_CHUNK_BYTES]
            if not chunk:
                continue
            if self.metrics.google_tts_first_audio_ms == 0.0:
                self.metrics.google_tts_first_audio_ms = self._elapsed_from_timeline()
                self.metrics.first_audio_chunk_created_ms = (
                    self.metrics.google_tts_first_audio_ms
                )
            self.metrics.audio_chunk_count += 1
            self.metrics.audio_bytes += len(chunk)
            yield chunk

    def _iter_audio(self) -> Iterator[bytes]:
        stream_started_at = perf_counter()
        self.metrics._stream_started_at = stream_started_at
        self.metrics.tts_stream_open_ms = self._elapsed_from_timeline()

        cacheable = bool(self._cache_text and is_cacheable_tts_text(self._cache_text))
        cache_key = streaming_tts_cache_key(self._cache_text) if cacheable else None
        self.metrics.cacheable = cacheable
        self.metrics.cache_key = cache_key

        if cache_key is not None:
            with _TTS_CACHE_LOCK:
                cached_audio = _STREAMING_TTS_CACHE.get(cache_key)
            if cached_audio is not None:
                self.metrics.cache_hit = True
                yield from self._iter_cached_audio(cached_audio)
                self.metrics.tts_total_ms = (perf_counter() - stream_started_at) * 1000.0
                return

        encoding_name = get_streaming_audio_encoding()
        try:
            texttospeech_module = self._owner._get_texttospeech_module()
            audio_encoding = getattr(texttospeech_module.AudioEncoding, encoding_name)
            streaming_config = texttospeech_module.StreamingSynthesizeConfig(
                voice=texttospeech_module.VoiceSelectionParams(
                    language_code=TTS_LANGUAGE_CODE,
                    name=TTS_VOICE_NAME,
                ),
                streaming_audio_config=texttospeech_module.StreamingAudioConfig(
                    audio_encoding=audio_encoding,
                ),
            )
            config_request = texttospeech_module.StreamingSynthesizeRequest(
                streaming_config=streaming_config,
            )
        except AttributeError as exc:
            self.metrics.error = str(exc)
            self.metrics.tts_total_ms = (perf_counter() - stream_started_at) * 1000.0
            raise GoogleStreamingTTSError(
                f"Google streaming audio encoding {encoding_name!r} is unavailable."
            ) from exc
        except GoogleStreamingTTSError as exc:
            self.metrics.error = str(exc)
            self.metrics.tts_total_ms = (perf_counter() - stream_started_at) * 1000.0
            raise
        except Exception as exc:
            self.metrics.error = str(exc)
            self.metrics.tts_total_ms = (perf_counter() - stream_started_at) * 1000.0
            raise GoogleStreamingTTSError(
                f"Google Cloud streaming TTS setup failed: {exc}"
            ) from exc

        sent_text = False
        cache_parts: list[str] = []

        def request_generator() -> Iterator[Any]:
            nonlocal sent_text
            # Google requires exactly one config request and requires it to be
            # the first message in the bidirectional request stream.
            yield config_request
            for text in self._text_chunks:
                if self._is_cancelled():
                    return
                text = str(text or "")
                if not text.strip():
                    continue
                if not sent_text:
                    sent_text = True
                    self.metrics.first_tts_text_sent_ms = self._elapsed_from_timeline()
                if cacheable:
                    cache_parts.append(text)
                yield texttospeech_module.StreamingSynthesizeRequest(
                    input=texttospeech_module.StreamingSynthesisInput(text=text),
                )

        responses: Any | None = None
        cache_audio = bytearray()
        try:
            client = self._owner._get_client(texttospeech_module)
            self.metrics.external_api_calls = 1
            responses = client.streaming_synthesize(
                request_generator(),
                timeout=self._timeout_sec,
            )
            self._active_call = responses
            for response in responses:
                if self._is_cancelled():
                    self._cancel_rpc(responses)
                    return
                audio = bytes(getattr(response, "audio_content", b"") or b"")
                if not audio:
                    continue
                if self.metrics.google_tts_first_audio_ms == 0.0:
                    self.metrics.google_tts_first_audio_ms = self._elapsed_from_timeline()
                    self.metrics.first_audio_chunk_created_ms = (
                        self.metrics.google_tts_first_audio_ms
                    )
                self.metrics.audio_chunk_count += 1
                self.metrics.audio_bytes += len(audio)
                if cacheable:
                    cache_audio.extend(audio)
                yield audio

            # Only successful, allow-listed, static Google output is cached.
            # Personalized or medical text never reaches this store.
            if (
                cacheable
                and cache_parts
                and cache_audio
                and _normalize_cache_text("".join(cache_parts))
                == _normalize_cache_text(self._cache_text or "")
            ):
                with _TTS_CACHE_LOCK:
                    _STREAMING_TTS_CACHE[cache_key] = bytes(cache_audio)
        except GeneratorExit:
            self._cancel_rpc(responses)
            raise
        except Exception as exc:
            if self._is_cancelled():
                self._cancel_rpc(responses)
                return
            self.metrics.error = str(exc)
            raise GoogleStreamingTTSError(
                f"Google Cloud streaming TTS failed: {exc}"
            ) from exc
        finally:
            self._active_call = None
            self.metrics.tts_total_ms = (perf_counter() - stream_started_at) * 1000.0


class GoogleStreamingTTS:
    """Reusable Google Cloud bidirectional streaming TTS client.

    A single instance owns one lazily-created official ``TextToSpeechClient``
    and can serve multiple turns.  Each call to :meth:`stream` creates one
    independent RPC and sends exactly one ``StreamingSynthesizeConfig`` before
    incremental ``StreamingSynthesisInput`` messages.
    """

    def __init__(
        self,
        *,
        client: Any | None = None,
        texttospeech_module: Any | None = None,
        client_factory: Callable[[Any], Any] | None = None,
    ) -> None:
        self._client = client
        self._texttospeech_module = texttospeech_module
        self._client_factory = client_factory or _build_google_streaming_client
        self._client_lock = RLock()

    def _get_texttospeech_module(self) -> Any:
        if self._texttospeech_module is None:
            with self._client_lock:
                if self._texttospeech_module is None:
                    self._texttospeech_module = _load_google_texttospeech_module()
        return self._texttospeech_module

    def _get_client(self, texttospeech_module: Any) -> Any:
        if self._client is None:
            with self._client_lock:
                if self._client is None:
                    self._client = self._client_factory(texttospeech_module)
        return self._client

    def stream(
        self,
        text_chunks: Iterable[str],
        *,
        cancel_event: Any | None = None,
        cache_text: str | None = None,
        timeline_started_at: float | None = None,
        timeout_sec: float | None = None,
    ) -> _GoogleStreamingAudioIterator:
        """Return an iterator that yields Google audio chunks immediately."""
        configured_timeout = os.environ.get(
            "GOOGLE_TTS_STREAM_TIMEOUT_SEC",
            str(STREAMING_TTS_TIMEOUT_SEC),
        )
        try:
            timeout = float(timeout_sec if timeout_sec is not None else configured_timeout)
        except (TypeError, ValueError):
            timeout = STREAMING_TTS_TIMEOUT_SEC
        return _GoogleStreamingAudioIterator(
            self,
            text_chunks,
            cancel_event=cancel_event,
            cache_text=cache_text,
            timeline_started_at=timeline_started_at,
            timeout_sec=timeout,
        )

    def stream_text(
        self,
        text: str,
        *,
        cancel_event: Any | None = None,
        timeline_started_at: float | None = None,
        timeout_sec: float | None = None,
    ) -> _GoogleStreamingAudioIterator:
        """Stream one complete phrase, using the safe static cache if eligible."""
        return self.stream(
            [text],
            cancel_event=cancel_event,
            cache_text=text,
            timeline_started_at=timeline_started_at,
            timeout_sec=timeout_sec,
        )


_DEFAULT_STREAMING_TTS: GoogleStreamingTTS | None = None
_DEFAULT_STREAMING_TTS_LOCK = RLock()


def get_google_streaming_tts() -> GoogleStreamingTTS:
    """Return the process-reused Google streaming client abstraction."""
    global _DEFAULT_STREAMING_TTS
    if _DEFAULT_STREAMING_TTS is None:
        with _DEFAULT_STREAMING_TTS_LOCK:
            if _DEFAULT_STREAMING_TTS is None:
                _DEFAULT_STREAMING_TTS = GoogleStreamingTTS()
    return _DEFAULT_STREAMING_TTS


def reset_google_streaming_tts_for_tests() -> None:
    """Drop the lazy client so tests can inject a fresh fake transport."""
    global _DEFAULT_STREAMING_TTS
    with _DEFAULT_STREAMING_TTS_LOCK:
        _DEFAULT_STREAMING_TTS = None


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
