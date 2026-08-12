import { useCallback, useEffect, useRef, useState } from 'react';
import { synthesizeSpeech } from '../services/api';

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

  const cleanupAudio = useCallback(() => {
    const stream = streamRef.current;
    if (stream) {
      stream.cancelled = true;
      stream.pending.length = 0;
      stream.pendingBytes = 0;
      stream.capacityWaiters.splice(0).forEach((waiter) => waiter.resolve(false));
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
      audioRef.current = null;
    }
    if (urlRef.current) {
      URL.revokeObjectURL(urlRef.current);
      urlRef.current = null;
    }
  }, []);

  const cancel = useCallback(() => {
    requestIdRef.current += 1;
    if (ttsAbortRef.current) {
      ttsAbortRef.current.abort();
      ttsAbortRef.current = null;
    }
    cleanupAudio();
    setIsSpeaking(false);
  }, [cleanupAudio]);

  const startStreaming = useCallback((mimeType, options = {}) => {
    cancel();
    if (
      typeof window === 'undefined'
      || !window.MediaSource
      || !window.MediaSource.isTypeSupported(mimeType)
    ) {
      return false;
    }

    const requestId = requestIdRef.current;
    const mediaSource = new MediaSource();
    const audio = new Audio();
    const url = URL.createObjectURL(mediaSource);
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
      mimeType,
      options,
    };
    streamRef.current = stream;
    audioRef.current = audio;
    urlRef.current = url;
    audio.src = url;
    audio.preload = 'auto';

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
          sourceBuffer.appendBuffer(chunk);
          if (!stream.playRequested) {
            stream.playRequested = true;
            audio.play().catch(() => {
              // Autoplay policy can reject a stream; never switch providers.
              setIsSpeaking(false);
            });
          }
        } catch {
          setIsSpeaking(false);
          cleanupAudio();
        }
        return;
      }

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
        stream.sourceBuffer = mediaSource.addSourceBuffer(mimeType);
        stream.sourceBuffer.addEventListener('updateend', pump);
        pump();
      } catch {
        setIsSpeaking(false);
        cleanupAudio();
      }
    };
    mediaSource.addEventListener('sourceopen', onSourceOpen, { once: true });

    audio.onplay = () => {
      if (!streamIsCurrent(stream, streamRef.current, requestIdRef.current)) return;
      setIsSpeaking(true);
      if (!stream.playbackReported) {
        stream.playbackReported = true;
        options.onStart?.('google_cloud_tts_streaming', {
          startedAtMs: Date.now(),
        });
      }
    };
    audio.ontimeupdate = pump;
    audio.onprogress = pump;
    audio.onended = () => {
      if (!streamIsCurrent(stream, streamRef.current, requestIdRef.current)) return;
      setIsSpeaking(false);
      cleanupAudio();
    };
    audio.onerror = () => {
      if (!streamIsCurrent(stream, streamRef.current, requestIdRef.current)) return;
      setIsSpeaking(false);
      cleanupAudio();
    };
    return true;
  }, [cancel, cleanupAudio]);

  const appendStreamingChunk = useCallback(async (audioContent, identifiers = {}) => {
    const stream = streamRef.current;
    if (!streamIsCurrent(stream, streamRef.current, requestIdRef.current, identifiers) || !audioContent) {
      return false;
    }

    let chunk;
    try {
      chunk = decodeBase64(audioContent);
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
    stream.pump?.();
  }, []);

  const playBatchAudio = useCallback((cloudAudio, options = {}) => {
    try {
      const bytes = decodeBase64(cloudAudio);
      const url = URL.createObjectURL(new Blob([bytes], { type: 'audio/mp3' }));
      const audio = new Audio(url);
      const requestId = requestIdRef.current;
      urlRef.current = url;
      audioRef.current = audio;
      audio.onplay = () => {
        if (audioRef.current !== audio || requestId !== requestIdRef.current) return;
        setIsSpeaking(true);
        options.onStart?.('google_cloud_tts', { startedAtMs: Date.now() });
      };
      audio.onended = () => {
        if (audioRef.current !== audio || requestId !== requestIdRef.current) return;
        setIsSpeaking(false);
        cleanupAudio();
      };
      audio.onerror = () => {
        if (audioRef.current !== audio || requestId !== requestIdRef.current) return;
        setIsSpeaking(false);
        cleanupAudio();
      };
      audio.play().catch(() => {
        setIsSpeaking(false);
        cleanupAudio();
      });
    } catch {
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
