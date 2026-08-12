import { useCallback, useEffect, useRef, useState } from 'react';
import { synthesizeSpeech } from '../services/api';

function cleanSpeechText(text) {
  return text
    .replace(/[\u2011\u2013\u2014]/g, '-')
    .replace(/[\u201c\u201d]/g, '"')
    .replace(/[\u2018\u2019]/g, "'")
    .replace(/[*_`#]/g, '')
    .replace(/\s+/g, ' ')
    .trim();
}

export function useSpeechSynthesis() {
  const [isSpeaking, setIsSpeaking] = useState(false);
  const audioRef = useRef(null);
  const urlRef = useRef(null);
  const ttsAbortRef = useRef(null);
  const requestIdRef = useRef(0);

  const cleanupAudio = useCallback(() => {
    if (audioRef.current) {
      audioRef.current.pause();
      audioRef.current.onplay = null;
      audioRef.current.onended = null;
      audioRef.current.onerror = null;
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
    if ('speechSynthesis' in window) window.speechSynthesis.cancel();
    cleanupAudio();
    setIsSpeaking(false);
  }, [cleanupAudio]);

  const speakBrowser = useCallback((text, options = {}) => {
    if (!('speechSynthesis' in window) || !text?.trim()) return;
    const utterance = new SpeechSynthesisUtterance(cleanSpeechText(text));
    utterance.rate = 1;
    utterance.onstart = () => {
      setIsSpeaking(true);
      options.onStart?.('browser');
    };
    utterance.onend = () => setIsSpeaking(false);
    utterance.onerror = () => setIsSpeaking(false);
    window.speechSynthesis.speak(utterance);
  }, []);

  const speak = useCallback(async (text, audioContent = null, options = {}) => {
    cancel();
    if (!text?.trim()) return;

    const requestId = requestIdRef.current;
    let cloudAudio = audioContent;

    // Fast-path responses deliberately omit inline audio so text can return
    // immediately. Fetch Google Cloud TTS here before using browser speech.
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

    if (requestId !== requestIdRef.current) return;

    if (cloudAudio) {
      try {
        const binary = atob(cloudAudio);
        const bytes = Uint8Array.from(binary, (character) => character.charCodeAt(0));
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
          cleanupAudio();
          speakBrowser(text, options);
        };
        audio.play().catch(() => {
          cleanupAudio();
          speakBrowser(text, options);
        });
        return;
      } catch {
        // Fall through to browser speech if the returned audio is malformed.
      }
    }

    // This is only a provider/browser failure fallback. It is no longer the
    // normal path when GOOGLE_TTS_API_KEY and Cloud TTS are configured.
    speakBrowser(text, options);
  }, [cancel, cleanupAudio, speakBrowser]);

  useEffect(() => () => cancel(), [cancel]);

  return { isSpeaking, speak, cancel };
}
