import { useCallback, useEffect, useRef, useState } from 'react';
import { synthesizeSpeech } from '../services/api';
import {
  createAudioTrace,
  deriveAudioTrace,
  getAudioStartBufferMs,
  monotonicNow,
} from '../services/audioTelemetry';

// These limits apply to the client-side queue, not to the Google response.
// When the high-water mark is reached, streamMessage awaits capacity so the
// fetch reader applies network backpressure instead of accumulating audio in
// JavaScript memory.
const MAX_PENDING_CHUNKS = 24;
const MAX_PENDING_BYTES = 512 * 1024;
const MAX_MEDIA_BUFFER_SECONDS = 30;
const KEEP_MEDIA_BUFFER_SECONDS = 12;

function decodeBase64(base64) {
  const binary = atob(base64);
  const bytes = new Uint8Array(binary.length);
  for (let index = 0; index < binary.length; index += 1) {
    bytes[index] = binary.charCodeAt(index);
  }
  return bytes;
}

function supportedMimeType(mimeType) {
  if (
    typeof window === 'undefined'
    || typeof window.MediaSource !== 'function'
    || typeof window.MediaSource.isTypeSupported !== 'function'
  ) return null;
  const candidates = [
    mimeType,
    mimeType?.replace('; codecs="opus"', ';codecs=opus'),
    mimeType?.replace('; codecs="opus"', '; codecs=opus'),
  ].filter(Boolean);
  return candidates.find((candidate) => window.MediaSource.isTypeSupported(candidate)) || null;
}

function streamIsCurrent(stream, currentStream, requestId, identifiers = {}) {
  if (!stream || stream !== currentStream || stream.cancelled || stream.requestId !== requestId) {
    return false;
  }
  if (identifiers.sessionId && stream.sessionId && identifiers.sessionId !== stream.sessionId) {
    return false;
  }
  if (identifiers.turnId && stream.turnId && identifiers.turnId !== stream.turnId) {
    return false;
  }
  return true;
}

export function useSpeechSynthesis() {
  const [isSpeaking, setIsSpeaking] = useState(false);
  const audioRef = useRef(null);
  const urlRef = useRef(null);
  const streamRef = useRef(null);
  const ttsAbortRef = useRef(null);
  const requestIdRef = useRef(0);

  const cleanupAudio = useCallback((reason = 'cancelled') => {
    const stream = streamRef.current;
    if (stream) {
      if (reason === 'barge_in' && !Number.isFinite(stream.trace.barge_in_to_audio_stop_ms)) {
        stream.trace.barge_in_to_audio_stop_ms = 0;
      }
      stream.cancelled = true;
      stream.pending.length = 0;
      stream.pendingBytes = 0;
      stream.capacityWaiters.splice(0).forEach((waiter) => waiter.resolve(false));
      if (reason === 'barge_in') {
        stream.options.onTrace?.(
          deriveAudioTrace(stream.trace),
          { phase: 'barge_in', final: false },
        );
      }
    }

    if (stream?.mediaSource?.readyState === 'open') {
      try {
        stream.mediaSource.endOfStream();
      } catch {
        // The media source may already have been closed by the browser.
      }
    }
    streamRef.current = null;

    if (audioRef.current) {
      audioRef.current.pause();
      audioRef.current.onplay = null;
      audioRef.current.onplaying = null;
      audioRef.current.ontimeupdate = null;
      audioRef.current.onprogress = null;
      audioRef.current.onended = null;
      audioRef.current.onerror = null;
      audioRef.current.src = '';
    }
    if (urlRef.current) {
      URL.revokeObjectURL(urlRef.current);
      urlRef.current = null;
    }
  }, []);

  const cancel = useCallback((reason = 'cancelled') => {
    requestIdRef.current += 1;
    if (ttsAbortRef.current) {
      ttsAbortRef.current.abort();
      ttsAbortRef.current = null;
    }
    const stream = streamRef.current;
    if (reason === 'barge_in' && stream?.audio && !stream.audio.paused) {
      const startedAt = monotonicNow();
      stream.audio.pause();
      stream.trace.t_audio_stopped = monotonicNow();
      stream.trace.barge_in_to_audio_stop_ms = stream.trace.t_audio_stopped - startedAt;
    }
    cleanupAudio(reason);
    setIsSpeaking(false);
  }, [cleanupAudio]);

  const startStreaming = useCallback((mimeType, options = {}) => {
    cancel();
    const resolvedMimeType = supportedMimeType(mimeType);
    if (!resolvedMimeType || typeof window.Audio !== 'function') {
      options.onUnsupported?.({
        reason: typeof window.MediaSource !== 'function'
          ? 'media_source_unavailable'
          : !resolvedMimeType
            ? 'media_source_mime_unsupported'
            : 'audio_element_unavailable',
        requestedMimeType: mimeType,
      });
      return false;
    }

    const requestId = requestIdRef.current;
    const mediaSource = new MediaSource();
    const audio = audioRef.current || new Audio();
    const url = URL.createObjectURL(mediaSource);
    const startBufferMs = getAudioStartBufferMs(options.startBufferMs);
    audio.pause();
    audio.src = '';
    const stream = {
      requestId,
      sessionId: options.sessionId || null,
      turnId: options.turnId || null,
      audio,
      mediaSource,
      sourceBuffer: null,
      pending: [],
      pendingBytes: 0,
      capacityWaiters: [],
      ended: false,
      cancelled: false,
      playRequested: false,
      playbackReported: false,
      sourceOpen: false,
      mimeType: resolvedMimeType,
      options,
      startBufferMs,
      trace: createAudioTrace(startBufferMs),
    };
    stream.trace.audio_mime_type = resolvedMimeType;
    streamRef.current = stream;
    audioRef.current = audio;
    urlRef.current = url;
    audio.src = url;
    audio.preload = 'auto';
    audio.playsInline = true;

    const hasCapacity = (bytes) => (
      stream.pending.length < MAX_PENDING_CHUNKS
      && stream.pendingBytes + bytes <= MAX_PENDING_BYTES
    );

    const releaseCapacityWaiters = () => {
      if (stream.cancelled) return;
      let index = 0;
      while (index < stream.capacityWaiters.length) {
        const waiter = stream.capacityWaiters[index];
        if (!hasCapacity(waiter.bytes)) {
          index += 1;
          continue;
        }
        stream.capacityWaiters.splice(index, 1);
        waiter.resolve(true);
      }
    };

    stream.waitForCapacity = (bytes) => {
      if (stream.cancelled || !streamIsCurrent(stream, streamRef.current, requestIdRef.current)) {
        return Promise.resolve(false);
      }
      if (hasCapacity(bytes)) return Promise.resolve(true);
      return new Promise((resolve) => stream.capacityWaiters.push({ bytes, resolve }));
    };
    stream.releaseCapacityWaiters = releaseCapacityWaiters;

    const bufferedDuration = () => {
      if (!stream.sourceBuffer?.buffered?.length) return 0;
      const buffered = stream.sourceBuffer.buffered;
      const end = buffered.end(buffered.length - 1);
      return Math.max(0, end - (audio.currentTime || 0));
    };

    const recordQueueDepth = () => {
      const depthMs = bufferedDuration() * 1000;
      if (!Number.isFinite(depthMs)) return;
      stream.trace.minimum_queue_depth_ms = stream.trace.minimum_queue_depth_ms == null
        ? depthMs
        : Math.min(stream.trace.minimum_queue_depth_ms, depthMs);
      stream.trace.maximum_queue_depth_ms = stream.trace.maximum_queue_depth_ms == null
        ? depthMs
        : Math.max(stream.trace.maximum_queue_depth_ms, depthMs);
      stream.trace._queue_depth_total_ms += depthMs;
      stream.trace._queue_depth_samples += 1;
    };

    const emitTrace = (phase, final = false) => {
      stream.options.onTrace?.(
        deriveAudioTrace(stream.trace),
        { phase, final },
      );
    };

    const finishUnderrun = () => {
      if (stream.trace._waiting_started == null) return;
      stream.trace.audio_underrun_total_ms += Math.max(
        0,
        monotonicNow() - stream.trace._waiting_started,
      );
      stream.trace._waiting_started = null;
    };

    const schedulePlaybackIfReady = () => {
      if (stream.playRequested || stream.cancelled) return;
      const depthMs = bufferedDuration() * 1000;
      recordQueueDepth();
      const hasStartupBuffer = Number.isFinite(depthMs) && depthMs >= stream.startBufferMs;
      const hasFinishedBuffer = stream.ended && Number.isFinite(depthMs) && depthMs > 0;
      if (!hasStartupBuffer && !hasFinishedBuffer) return;

      stream.playRequested = true;
      stream.trace.t_first_audio_scheduled = monotonicNow();
      stream.trace.t_first_audio_scheduled_wall_ms = Date.now();
      audio.play().catch(() => {
        // Autoplay policy can reject a stream; never switch providers.
        emitTrace('play_rejected', true);
        setIsSpeaking(false);
      });
    };

    const trimBufferedAudio = () => {
      const sourceBuffer = stream.sourceBuffer;
      if (!sourceBuffer || sourceBuffer.updating || !sourceBuffer.buffered.length) return false;
      const buffered = sourceBuffer.buffered;
      const start = buffered.start(0);
      const currentTime = audio.currentTime || 0;
      const removeEnd = currentTime - KEEP_MEDIA_BUFFER_SECONDS;
      if (removeEnd <= start + 0.05) return false;
      try {
        sourceBuffer.remove(start, removeEnd);
        return true;
      } catch {
        return false;
      }
    };

    const pump = () => {
      if (!streamIsCurrent(stream, streamRef.current, requestIdRef.current)) return;
      const sourceBuffer = stream.sourceBuffer;
      if (!sourceBuffer || sourceBuffer.updating) return;

      if (bufferedDuration() > MAX_MEDIA_BUFFER_SECONDS) {
        // Wait for playback to advance enough to trim old media. This keeps
        // the MSE buffer bounded even when the network is faster than audio.
        trimBufferedAudio();
        return;
      }

      if (stream.pending.length) {
        const chunk = stream.pending.shift();
        stream.pendingBytes -= chunk.byteLength;
        releaseCapacityWaiters();
        try {
          stream.trace.t_audio_buffer_append_start = stream.trace.t_audio_buffer_append_start
            ?? monotonicNow();
          sourceBuffer.appendBuffer(chunk);
          if (stream.trace.t_audio_buffer_enqueued == null) {
            stream.trace.t_audio_buffer_enqueued = monotonicNow();
          }
        } catch {
          emitTrace('append_error', true);
          setIsSpeaking(false);
          cleanupAudio();
        }
        return;
      }

      schedulePlaybackIfReady();
      if (stream.ended && stream.mediaSource.readyState === 'open') {
        try {
          stream.mediaSource.endOfStream();
        } catch {
          // The browser may have ended the stream concurrently.
        }
      }
    };
    stream.pump = pump;

    const onSourceOpen = () => {
      if (!streamIsCurrent(stream, streamRef.current, requestIdRef.current)) return;
      stream.sourceOpen = true;
      try {
        stream.sourceBuffer = mediaSource.addSourceBuffer(resolvedMimeType);
        stream.sourceBuffer.addEventListener('updateend', () => {
          stream.trace.t_audio_buffer_append_end = stream.trace.t_audio_buffer_append_end
            ?? monotonicNow();
          recordQueueDepth();
          schedulePlaybackIfReady();
          pump();
        });
        pump();
      } catch {
        setIsSpeaking(false);
        cleanupAudio();
      }
    };
    mediaSource.addEventListener('sourceopen', onSourceOpen, { once: true });

    audio.onplay = () => {
      if (!streamIsCurrent(stream, streamRef.current, requestIdRef.current)) return;
      stream.trace.t_audio_play_event = monotonicNow();
    };
    audio.onplaying = () => {
      if (!streamIsCurrent(stream, streamRef.current, requestIdRef.current)) return;
      finishUnderrun();
      recordQueueDepth();
      if (stream.trace.t_first_audio_playback_started == null) {
        stream.trace.t_first_audio_playback_started = monotonicNow();
        stream.trace.t_first_audio_playback_started_wall_ms = Date.now();
      }
      setIsSpeaking(true);
      if (!stream.playbackReported) {
        stream.playbackReported = true;
        const playbackTrace = deriveAudioTrace(stream.trace);
        options.onStart?.('google_cloud_tts_streaming', {
          startedAtMs: Date.now(),
          startedAtPerfMs: stream.trace.t_first_audio_playback_started,
          trace: playbackTrace,
        });
        emitTrace('first_audio_playback_started', false);
      }
    };
    audio.onwaiting = () => {
      if (!streamIsCurrent(stream, streamRef.current, requestIdRef.current)) return;
      if (stream.playbackReported && stream.trace._waiting_started == null) {
        stream.trace.audio_underrun_count += 1;
        stream.trace._waiting_started = monotonicNow();
      }
      recordQueueDepth();
    };
    audio.ontimeupdate = () => {
      recordQueueDepth();
      pump();
    };
    audio.onprogress = () => {
      recordQueueDepth();
      pump();
    };
    audio.onended = () => {
      if (!streamIsCurrent(stream, streamRef.current, requestIdRef.current)) return;
      finishUnderrun();
      emitTrace('audio_ended', true);
      setIsSpeaking(false);
      cleanupAudio();
    };
    audio.onerror = () => {
      if (!streamIsCurrent(stream, streamRef.current, requestIdRef.current)) return;
      emitTrace('audio_error', true);
      setIsSpeaking(false);
      cleanupAudio();
    };
    return true;
  }, [cancel, cleanupAudio]);

  const appendStreamingChunk = useCallback(async (
    audioContent,
    identifiers = {},
    audioMeta = {},
  ) => {
    const stream = streamRef.current;
    if (!streamIsCurrent(stream, streamRef.current, requestIdRef.current, identifiers) || !audioContent) {
      return false;
    }

    const chunkReceivedAt = monotonicNow();
    stream.trace.audio_chunk_count += 1;
    if (stream.trace.t_client_first_audio_chunk_received == null) {
      stream.trace.t_client_first_audio_chunk_received = chunkReceivedAt;
      stream.trace.t_client_first_audio_chunk_received_wall_ms = Date.now();
      stream.trace.t_server_first_audio_created = Number.isFinite(
        Number(audioMeta.serverAudioCreatedAtMs),
      )
        ? Number(audioMeta.serverAudioCreatedAtMs)
        : null;
      stream.trace.t_server_first_audio_created_ms = Number.isFinite(
        Number(audioMeta.serverAudioCreatedMs),
      )
        ? Number(audioMeta.serverAudioCreatedMs)
        : null;
    } else if (stream.trace.t_second_audio_chunk_received == null) {
      stream.trace.t_second_audio_chunk_received = chunkReceivedAt;
    }

    let chunk;
    try {
      if (stream.trace.t_audio_chunk_decode_start == null) {
        stream.trace.t_audio_chunk_decode_start = monotonicNow();
      }
      chunk = decodeBase64(audioContent);
      if (stream.trace.t_audio_chunk_decode_end == null) {
        stream.trace.t_audio_chunk_decode_end = monotonicNow();
      }
    } catch {
      setIsSpeaking(false);
      cleanupAudio();
      return false;
    }
    if (!chunk.byteLength || chunk.byteLength > MAX_PENDING_BYTES) {
      setIsSpeaking(false);
      cleanupAudio();
      return false;
    }

    stream.trace.audio_bytes += chunk.byteLength;

    const accepted = await stream.waitForCapacity(chunk.byteLength);
    if (!accepted || !streamIsCurrent(stream, streamRef.current, requestIdRef.current, identifiers)) {
      return false;
    }
    stream.pending.push(chunk);
    stream.pendingBytes += chunk.byteLength;
    if (stream.sourceOpen) stream.pump?.();
    return true;
  }, [cleanupAudio]);

  const finishStreaming = useCallback((identifiers = {}) => {
    const stream = streamRef.current;
    if (!streamIsCurrent(stream, streamRef.current, requestIdRef.current, identifiers)) return;
    stream.ended = true;
    stream.trace.t_stream_done = monotonicNow();
    stream.options.onTrace?.(
      deriveAudioTrace(stream.trace),
      { phase: 'stream_done', final: true },
    );
    stream.pump?.();
  }, []);

  const playBatchAudio = useCallback((cloudAudio, options = {}) => {
    const trace = createAudioTrace(0);
    trace.audio_transport = 'batch_mp3_fallback';
    trace.audio_mime_type = 'audio/mp3';
    trace.t_client_first_audio_chunk_received = monotonicNow();
    trace.t_client_first_audio_chunk_received_wall_ms = Date.now();
    trace.audio_chunk_count = 1;
    try {
      trace.t_audio_chunk_decode_start = monotonicNow();
      const bytes = decodeBase64(cloudAudio);
      trace.t_audio_chunk_decode_end = monotonicNow();
      trace.audio_bytes = bytes.byteLength;
      const url = URL.createObjectURL(new Blob([bytes], { type: 'audio/mp3' }));
      const audio = audioRef.current || new Audio();
      const requestId = requestIdRef.current;
      audio.pause();
      audio.src = url;
      audio.preload = 'auto';
      audio.playsInline = true;
      audio.load?.();
      trace.t_audio_buffer_enqueued = monotonicNow();
      trace.t_first_audio_scheduled = monotonicNow();
      trace.t_stream_done = trace.t_first_audio_scheduled;
      urlRef.current = url;
      audioRef.current = audio;
      audio.onplay = () => {
        if (audioRef.current !== audio || requestId !== requestIdRef.current) return;
      };
      audio.onplaying = () => {
        if (audioRef.current !== audio || requestId !== requestIdRef.current) return;
        trace.t_first_audio_playback_started = monotonicNow();
        trace.t_first_audio_playback_started_wall_ms = Date.now();
        setIsSpeaking(true);
        options.onStart?.('google_cloud_tts', {
          startedAtMs: Date.now(),
          trace: deriveAudioTrace(trace),
        });
        options.onTrace?.(deriveAudioTrace(trace), { phase: 'first_audio_playback_started', final: false });
      };
      audio.onended = () => {
        if (audioRef.current !== audio || requestId !== requestIdRef.current) return;
        options.onTrace?.(deriveAudioTrace(trace), { phase: 'audio_ended', final: true });
        setIsSpeaking(false);
        cleanupAudio();
      };
      audio.onerror = () => {
        if (audioRef.current !== audio || requestId !== requestIdRef.current) return;
        options.onTrace?.(deriveAudioTrace(trace), { phase: 'audio_error', final: true });
        setIsSpeaking(false);
        cleanupAudio();
      };
      audio.play().catch(() => {
        options.onTrace?.(deriveAudioTrace(trace), { phase: 'play_rejected', final: true });
        setIsSpeaking(false);
        cleanupAudio();
      });
    } catch {
      options.onTrace?.(deriveAudioTrace(trace), { phase: 'decode_error', final: true });
      setIsSpeaking(false);
    }
  }, [cleanupAudio]);

  const speak = useCallback(async (text, audioContent = null, options = {}) => {
    cancel();
    if (!text?.trim()) return;

    const requestId = requestIdRef.current;
    let cloudAudio = audioContent;
    if (!cloudAudio && options.googleTts !== false) {
      const controller = new AbortController();
      ttsAbortRef.current = controller;
      try {
        const data = await synthesizeSpeech(
          text,
          options.sessionId,
          options.turnId,
          controller.signal,
        );
        if (requestId !== requestIdRef.current) return;
        cloudAudio = data?.audio_content || null;
      } catch {
        if (requestId !== requestIdRef.current) return;
      } finally {
        if (ttsAbortRef.current === controller) ttsAbortRef.current = null;
      }
    }

    if (requestId !== requestIdRef.current || !cloudAudio) return;
    playBatchAudio(cloudAudio, options);
  }, [cancel, playBatchAudio]);

  useEffect(() => () => cancel(), [cancel]);

  return {
    isSpeaking,
    speak,
    cancel,
    startStreaming,
    appendStreamingChunk,
    finishStreaming,
  };
}
