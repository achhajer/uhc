import { useCallback, useEffect, useRef, useState } from 'react';

export function useSpeechSynthesis() {
  const [isSpeaking, setIsSpeaking] = useState(false);
  const audioRef = useRef(null);
  const urlRef = useRef(null);

  const cancel = useCallback(() => {
    if ('speechSynthesis' in window) window.speechSynthesis.cancel();
    if (audioRef.current) {
      audioRef.current.pause();
      audioRef.current = null;
    }
    if (urlRef.current) {
      URL.revokeObjectURL(urlRef.current);
      urlRef.current = null;
    }
    setIsSpeaking(false);
  }, []);

  const speak = useCallback((text, audioContent = null, options = {}) => {
    cancel();
    if (audioContent) {
      try {
        const binary = atob(audioContent);
        const bytes = Uint8Array.from(binary, (character) => character.charCodeAt(0));
        const url = URL.createObjectURL(new Blob([bytes], { type: 'audio/mp3' }));
        const audio = new Audio(url);
        urlRef.current = url;
        audioRef.current = audio;
        audio.onplay = () => {
          setIsSpeaking(true);
          options.onStart?.('audio');
        };
        audio.onended = () => {
          setIsSpeaking(false);
          URL.revokeObjectURL(url);
          urlRef.current = null;
          audioRef.current = null;
        };
        audio.onerror = () => cancel();
        audio.play().catch(() => cancel());
        return;
      } catch {
        // Browser speech is the safe fallback when cloud audio is unavailable.
      }
    }

    if (!('speechSynthesis' in window) || !text?.trim()) return;
    const cleanText = text
      .replace(/[\u2011\u2013\u2014]/g, '-')
      .replace(/[“”]/g, '"')
      .replace(/[‘’]/g, "'")
      .replace(/[*_`#]/g, '')
      .replace(/\s+/g, ' ')
      .trim();
    const utterance = new SpeechSynthesisUtterance(cleanText);
    utterance.rate = 1;
    utterance.onstart = () => {
      setIsSpeaking(true);
      options.onStart?.('browser');
    };
    utterance.onend = () => setIsSpeaking(false);
    utterance.onerror = () => setIsSpeaking(false);
    window.speechSynthesis.speak(utterance);
  }, [cancel]);

  useEffect(() => () => cancel(), [cancel]);

  return { isSpeaking, speak, cancel };
}
