import { useCallback, useEffect, useRef, useState } from 'react';

const errorMessages = {
  'no-speech': "I didn't catch anything. You can try speaking again or type your question.",
  'audio-capture': "I couldn't access your microphone. You can continue by typing.",
  'not-allowed': 'Microphone access is blocked. You can enable it in your browser or continue by typing.',
  network: "I couldn't reach the voice service. Please try again or type your question.",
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
      if (event.error !== 'aborted') setError(errorMessages[event.error] || 'Voice input failed. You can continue by typing.');
      setIsListening(false);
    };
    recognition.onend = () => {
      recognitionRef.current = null;
      setIsListening(false);
      const text = transcriptRef.current.trim();
      setLiveTranscript('');
      if (text) callbackRef.current?.(text);
      else if (!manualStopRef.current) setError(errorMessages['no-speech']);
    };
    recognitionRef.current = recognition;
    try {
      recognition.start();
    } catch {
      recognitionRef.current = null;
      setIsListening(false);
      setError('Voice input could not start. You can continue by typing.');
    }
  }, [isListening, supported]);

  useEffect(() => () => recognitionRef.current?.abort(), []);

  return { isListening, liveTranscript, error, supported, start, stop, clearError: () => setError('') };
}
