import { useCallback, useEffect, useRef, useState } from 'react';
import { synthesizeSpeech } from '../services/api';

function decodeBase64(base64) {
  const binary = atob(base64);
  return Uint8Array.from(binary, (character) => character.charCodeAt(0));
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
      audio,
      mediaSource,
      sourceBuffer: null,
      pending: [],
      ended: false,
      started: false,
      sourceOpen: false,
      mimeType,
      options,
    };
    streamRef.current = stream;
    audioRef.current = audio;
    urlRef.current = url;
    audio.src = url;
    audio.preload = 'auto';

    const pump = () => {
      if (streamRef.current !== stream || !stream.sourceBuffer || stream.sourceBuffer.updating) return;
      if (stream.pending.length) {
        const chunk = stream.pending.shift();
        try {
          stream.sourceBuffer.appendBuffer(chunk);
          if (!stream.started) {
            stream.started = true;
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
      if (stream.ended && mediaSource.readyState === 'open') {
        try {
          mediaSource.endOfStream();
        } catch {
          // The browser may have ended the stream concurrently.
        }
      }
    };
    stream.pump = pump;

    const onSourceOpen = () => {
      if (streamRef.current !== stream) return;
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
      setIsSpeaking(true);
      options.onStart?.('google_cloud_tts_streaming');
    };
    audio.onended = () => {
      setIsSpeaking(false);
      cleanupAudio();
    };
    audio.onerror = () => {
      setIsSpeaking(false);
      cleanupAudio();
    };
    return true;
  }, [cancel, cleanupAudio]);

  const appendStreamingChunk = useCallback((audioContent) => {
    const stream = streamRef.current;
    if (!stream || stream.requestId !== requestIdRef.current || !audioContent) return;
    try {
      stream.pending.push(decodeBase64(audioContent));
      if (stream.sourceOpen) stream.pump?.();
    } catch {
      setIsSpeaking(false);
      cleanupAudio();
    }
  }, [cleanupAudio]);

  const finishStreaming = useCallback(() => {
    const stream = streamRef.current;
    if (!stream || stream.requestId !== requestIdRef.current) return;
    stream.ended = true;
    stream.pump?.();
  }, []);

  const playBatchAudio = useCallback((cloudAudio, options = {}) => {
    try {
      const bytes = decodeBase64(cloudAudio);
      const url = URL.createObjectURL(new Blob([bytes], { type: 'audio/mp3' }));
      const audio = new Audio(url);
      urlRef.current = url;
      audioRef.current = audio;
      audio.onplay = () => {
        setIsSpeaking(true);
        options.onStart?.('google_cloud_tts');
      };
      audio.onended = () => {
        setIsSpeaking(false);
        cleanupAudio();
      };
      audio.onerror = () => {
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
