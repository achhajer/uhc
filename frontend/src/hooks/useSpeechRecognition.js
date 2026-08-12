import { useCallback, useEffect, useRef, useState } from 'react';

const errorMessages = {
  'no-speech': "I didn't catch anything. Tap the microphone and try again.",
  'audio-capture': "I couldn't access your microphone. Check your microphone permissions and try again.",
  'not-allowed': 'Microphone access is blocked. Enable it in your browser to continue.',
  network: "I couldn't reach the voice service. Please try again.",
};

export function useSpeechRecognition({ onFinalTranscript, onBargeIn }) {
  const [isListening, setIsListening] = useState(false);
  const [liveTranscript, setLiveTranscript] = useState('');
  const [error, setError] = useState('');
  const [supported] = useState(() => Boolean(window.SpeechRecognition || window.webkitSpeechRecognition));
  const recognitionRef = useRef(null);
  const transcriptRef = useRef('');
  const manualStopRef = useRef(false);
  const callbackRef = useRef(onFinalTranscript);
  const bargeInRef = useRef(onBargeIn);

  useEffect(() => { callbackRef.current = onFinalTranscript; }, [onFinalTranscript]);
  useEffect(() => { bargeInRef.current = onBargeIn; }, [onBargeIn]);

  const stop = useCallback(() => {
    manualStopRef.current = true;
    recognitionRef.current?.stop();
    setIsListening(false);
  }, []);

  const start = useCallback(() => {
    if (!supported || recognitionRef.current || isListening) return;
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    bargeInRef.current?.();
    setError('');
    manualStopRef.current = false;
    transcriptRef.current = '';
    setLiveTranscript('');

    const recognition = new SpeechRecognition();
    recognition.continuous = false;
    recognition.interimResults = true;
    recognition.lang = 'en-US';
    recognition.onstart = () => setIsListening(true);
    recognition.onresult = (event) => {
      const text = Array.from(event.results)
        .map((result) => result[0]?.transcript || '')
        .join('');
      transcriptRef.current = text;
      setLiveTranscript(text);
    };
    recognition.onerror = (event) => {
      if (event.error !== 'aborted') setError(errorMessages[event.error] || 'Voice input failed. Please try again.');
      setIsListening(false);
    };
    recognition.onend = () => {
      recognitionRef.current = null;
      setIsListening(false);
      const text = transcriptRef.current.trim();
      setLiveTranscript('');
      if (text) {
        callbackRef.current?.(text, {
          eosAtMs: Date.now(),
          inputMode: 'voice',
        });
      }
      else if (!manualStopRef.current) setError(errorMessages['no-speech']);
    };
    recognitionRef.current = recognition;
    try {
      recognition.start();
    } catch {
      recognitionRef.current = null;
      setIsListening(false);
      setError('Voice input could not start. Please try again.');
    }
  }, [isListening, supported]);

  useEffect(() => () => recognitionRef.current?.abort(), []);

  return { isListening, liveTranscript, error, supported, start, stop, clearError: () => setError('') };
}
