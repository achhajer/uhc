import React, { useState, useEffect, useRef } from 'react';
import './App.css';

const BACKEND_URL = 'http://localhost:8000';

export default function App() {
  const [sessionId, setSessionId] = useState('');
  const [transcript, setTranscript] = useState([]);
  const [liveTranscript, setLiveTranscript] = useState('');
  const [isListening, setIsListening] = useState(false);
  const [isProcessing, setIsProcessing] = useState(false);
  const [isSpeaking, setIsSpeaking] = useState(false);
  const [memberCardData, setMemberCardData] = useState(null);
  const [currentStructuredData, setCurrentStructuredData] = useState(null);
  const [fallbackText, setFallbackText] = useState('');
  const [speechSupported, setSpeechSupported] = useState(true);

  const recognitionRef = useRef(null);
  const transcriptRef = useRef('');
  const chatEndRef = useRef(null);

  // 1. On page load: generate session_id immediately
  useEffect(() => {
    const newSessionId = crypto.randomUUID();
    setSessionId(newSessionId);

    // Check SpeechRecognition browser support
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRecognition) {
      setSpeechSupported(false);
    }
  }, []);

  // Scroll transcript to bottom on new messages
  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [transcript, liveTranscript]);

  // isMounted guard — prevents mic auto-restart if component unmounts or error state
  const isMountedRef = useRef(true);
  useEffect(() => {
    isMountedRef.current = true;
    return () => { isMountedRef.current = false; };
  }, []);

  // Speak agent reply via browser SpeechSynthesis (fallback path)
  // P0.1: auto-restarts mic 300ms after TTS ends (no more dead-air click required)
  const speakReply = (text, onEndCallback) => {
    if (!('speechSynthesis' in window)) {
      if (onEndCallback) onEndCallback();
      return;
    }

    window.speechSynthesis.cancel(); // cancel any active speech

    // Clean text for speech synthesis: strip asterisks, normalize hyphens/quotes, and collapse spaces
    const cleanText = (text || '')
      .replace(/[\u2011\u2013\u2014\u2015]/g, '-')
      .replace(/['']/g, "'")
      .replace(/[""]/g, '"')
      .replace(/\*/g, '')
      .replace(/#/g, '')
      .replace(/_/g, '')
      .replace(/`/g, '')
      .replace(/\s+/g, ' ')
      .trim();

    if (!cleanText) {
      if (onEndCallback) onEndCallback();
      return;
    }

    const utterance = new SpeechSynthesisUtterance(cleanText);
    utterance.rate = 1.0;
    utterance.pitch = 1.0;

    utterance.onstart = () => setIsSpeaking(true);

    utterance.onend = () => {
      setIsSpeaking(false);
      if (onEndCallback) onEndCallback();
      // P0.1: Auto-restart mic 300ms after TTS ends (no manual click needed)
      if (isMountedRef.current) {
        setTimeout(() => {
          if (isMountedRef.current && !isProcessing) {
            startListening();
          }
        }, 300);
      }
    };

    utterance.onerror = () => {
      setIsSpeaking(false);
      if (onEndCallback) onEndCallback();
    };

    window.speechSynthesis.speak(utterance);
  };

  // Play Cloud TTS audio (primary path) from a base64-encoded MP3 string.
  // On completion, auto-restarts the mic the same way speakReply does.
  // Returns true if playback started successfully, false on any error.
  const playCloudAudio = (audioBase64) => {
    try {
      const binary = atob(audioBase64);
      const bytes = new Uint8Array(binary.length);
      for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
      const blob = new Blob([bytes], { type: 'audio/mp3' });
      const url  = URL.createObjectURL(blob);

      const audio = new Audio(url);

      audio.onplay = () => setIsSpeaking(true);

      audio.onended = () => {
        setIsSpeaking(false);
        URL.revokeObjectURL(url);
        // Same auto-restart logic as speakReply
        if (isMountedRef.current) {
          setTimeout(() => {
            if (isMountedRef.current && !isProcessing) {
              startListening();
            }
          }, 300);
        }
      };

      audio.onerror = () => {
        setIsSpeaking(false);
        URL.revokeObjectURL(url);
      };

      audio.play();
      return true;
    } catch (err) {
      console.error('Cloud TTS playback error:', err);
      return false;
    }
  };

  // Helper to determine if a message is part of identity verification
  const isVerificationExchange = (text) => {
    if (!text) return false;
    const lower = text.toLowerCase();
    const spokenDigitWords = lower.trim().split(/\s+/);
    const isFourSpokenDigits = spokenDigitWords.length === 4 &&
      spokenDigitWords.every((word) => /^(zero|oh|one|two|three|four|five|six|seven|eight|nine)$/.test(word));
    return (
      lower.includes('social security') ||
      lower.includes('ssn') ||
      lower.includes('last four') ||
      lower.includes('last 4') ||
      lower.includes('birth year') ||
      lower.includes('verify your identity') ||
      /\b(?:born|birth)\b.*\b(?:19|20)\d{2}\b/.test(lower) ||
      /^\d{4}$/.test(text.trim()) ||
      isFourSpokenDigits
    );
  };

  // POST utterance to FastAPI backend
  const sendUtterance = async (text) => {
    if (!text.trim() || isProcessing) return;

    setIsProcessing(true);
    setLiveTranscript('');

    const isVerif = isVerificationExchange(text);
    setTranscript((prev) => [...prev, {
      role: 'user',
      text: isVerif ? 'Verification information provided' : text,
      isVerification: isVerif,
    }]);

    // Frontend timing for benchmarking
    const fetchStart = Date.now();

    // AbortController gives us a clean 90s timeout.
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 90_000);

    try {
      const response = await fetch(`${BACKEND_URL}/agent/message`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ session_id: sessionId, text }),
        signal: controller.signal,
      });

      clearTimeout(timeoutId);

      if (!response.ok) {
        throw new Error(`Server error (${response.status})`);
      }

      const data = await response.json();
      const replyText = data.reply_text || '';
      const sData = data.structured_data;
      const responseTs = Date.now();

      // Handle structured_data
      if (sData) {
        if (sData.type === 'member_card') {
          setMemberCardData(sData);
        } else {
          setCurrentStructuredData(sData);
        }
      }

      const replyVerif = isVerificationExchange(replyText);
      setTranscript((prev) => [
        ...prev,
        {
          role: 'assistant',
          text: replyVerif ? 'Verification information provided' : replyText,
          isVerification: replyVerif,
        },
      ]);

      // Play the agent reply — prefer Cloud TTS, fall back to browser TTS
      const ttsStart = Date.now();
      console.log(JSON.stringify({
        type: 'turn_timing',
        turn_id: data.turn_id,
        has_cloud_tts: !!data.audio_content,
        fetch_duration_ms: responseTs - fetchStart,
        tts_start_offset_ms: ttsStart - fetchStart,
      }));

      if (data.audio_content) {
        // Cloud TTS path — play MP3 decoded from base64
        const played = playCloudAudio(data.audio_content);
        if (!played) {
          // Decoding/playback failed — fall back to browser TTS
          speakReply(replyText);
        }
      } else {
        // Fallback: browser SpeechSynthesis (Cloud TTS was unavailable this turn)
        speakReply(replyText);
      }
    } catch (err) {
      clearTimeout(timeoutId);
      console.error('Error contacting backend:', err);
      let errMsg;
      if (err.name === 'AbortError') {
        errMsg = 'The request is taking longer than expected. Please wait a moment and try again.';
      } else if (err.message.includes('Failed to fetch') || err.message.includes('NetworkError')) {
        errMsg = 'Unable to reach the server. Please check that the backend is running and try again.';
      } else {
        errMsg = `Sorry, something went wrong (${err.message}). Please try again.`;
      }
      setTranscript((prev) => [...prev, { role: 'assistant', text: errMsg, isVerification: false }]);
      speakReply(errMsg);
    } finally {
      setIsProcessing(false);
    }

  };

  // P0.2: 800ms endpointing debounce — manual stop after silence so short auth
  // answers like "4002" don't wait the full 1.5-2s browser default before finalizing.
  const endpointTimerRef = useRef(null);

  // startListening — separated from toggleListening so auto-restart can call it directly
  const startListening = () => {
    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRecognition) return;

    // P0.1 barge-in: cancel any active TTS immediately
    if (window.speechSynthesis.speaking) {
      window.speechSynthesis.cancel();
      setIsSpeaking(false);
    }

    const recognition = new SpeechRecognition();
    recognition.continuous = false;
    recognition.interimResults = true;
    recognition.lang = 'en-US';

    recognition.onstart = () => {
      setIsListening(true);
      setLiveTranscript('');
      transcriptRef.current = '';
    };

    recognition.onresult = (event) => {
      // P0.1 barge-in: if TTS was still going, cancel it immediately
      if (window.speechSynthesis.speaking) {
        window.speechSynthesis.cancel();
        setIsSpeaking(false);
      }

      let currentText = '';
      for (let i = 0; i < event.results.length; i++) {
        currentText += event.results[i][0].transcript;
      }
      transcriptRef.current = currentText;
      setLiveTranscript(currentText);

      // P0.2: reset 800ms endpointing debounce on every new interim result
      if (endpointTimerRef.current) clearTimeout(endpointTimerRef.current);
      endpointTimerRef.current = setTimeout(() => {
        if (recognitionRef.current && isListening) {
          recognitionRef.current.stop();
        }
      }, 800);
    };

    recognition.onerror = (event) => {
      console.warn('Speech recognition error:', event.error);
      setIsListening(false);
      if (endpointTimerRef.current) clearTimeout(endpointTimerRef.current);
    };

    recognition.onend = () => {
      setIsListening(false);
      if (endpointTimerRef.current) clearTimeout(endpointTimerRef.current);
      const spokenText = transcriptRef.current.trim();
      if (spokenText) {
        sendUtterance(spokenText);
        transcriptRef.current = '';
      }
    };

    recognitionRef.current = recognition;
    recognition.start();
  };

  // Start / Stop Microphone Recording
  const toggleListening = () => {
    if (isListening) {
      if (recognitionRef.current) recognitionRef.current.stop();
      setIsListening(false);
      if (endpointTimerRef.current) clearTimeout(endpointTimerRef.current);
      return;
    }

    const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRecognition) {
      alert('Speech recognition is not supported in this browser. Please use Chrome or Edge.');
      return;
    }

    startListening();
  };

  const handleFallbackSubmit = (e) => {
    e.preventDefault();
    if (fallbackText.trim()) {
      sendUtterance(fallbackText.trim());
      setFallbackText('');
    }
  };

  return (
    <div className="app-container">
      {/* Header */}
      <header className="app-header">
        <div className="brand-section">
          <div className="brand-icon">UHC</div>
          <div>
            <h1 className="brand-title">Benefits & Coverage Voice Agent</h1>
            <p className="brand-subtitle">Conversational Member Assistant</p>
          </div>
        </div>
        <div className="browser-badge">
          <span>ℹ️ Works best in Chrome or Edge</span>
        </div>
      </header>

      {/* Persistent Member Verification Card (Appears after authentication) */}
      {memberCardData && (
        <div className="member-card-header fade-in">
          <div className="member-info">
            <div className="member-avatar">
              {memberCardData.name ? memberCardData.name.charAt(0) : 'U'}
            </div>
            <div className="member-details">
              <h3>{memberCardData.name}</h3>
              <p>Plan: <strong>{memberCardData.plan_name}</strong> | City: <strong>{memberCardData.preferred_city}</strong></p>
            </div>
          </div>
          <span className="verified-badge">✓ Verified Member</span>
        </div>
      )}

      {/* Voice Interaction Control Panel */}
      <section className="voice-panel">
        <div className="mic-button-container">
          <button
            className={`mic-button ${isListening ? 'listening' : ''} ${!speechSupported ? 'disabled' : ''}`}
            onClick={toggleListening}
            title={isListening ? 'Click to stop listening' : 'Click to start speaking'}
          >
            {isListening ? '🎙️' : '🎤'}
          </button>
        </div>

        <div className="status-indicator">
          {isListening && <span style={{ color: 'var(--uhc-cyan)' }}>Listening... Speak now</span>}
          {isProcessing && <span style={{ color: 'var(--uhc-warning)' }}>Thinking & searching tools...</span>}
          {isSpeaking && (
            <div className="speaking-waves">
              <span style={{ color: 'var(--uhc-blue)' }}>Agent speaking...</span>
              <div className="wave-bar"></div>
              <div className="wave-bar"></div>
              <div className="wave-bar"></div>
            </div>
          )}
          {!isListening && !isProcessing && !isSpeaking && (
            <span>Tap mic to speak your question</span>
          )}
        </div>

        {/* Live STT Preview */}
        {liveTranscript && (
          <div className="live-stt-preview">
          "{isVerificationExchange(liveTranscript) ? 'Verification information captured' : liveTranscript}"
          </div>
        )}

        {/* Text Input Fallback */}
        <form onSubmit={handleFallbackSubmit} className="fallback-input-form">
          <input
            type="text"
            className="fallback-input"
            placeholder="Type your message here if you prefer not to speak..."
            value={fallbackText}
            onChange={(e) => setFallbackText(e.target.value)}
            disabled={isListening || isProcessing}
          />
          <button type="submit" className="send-btn" disabled={isListening || isProcessing}>
            Send
          </button>
        </form>
      </section>

      {/* Dynamic Tool Result Cards */}
      {currentStructuredData && (
        <section className="cards-container fade-in">
          {/* Deterministic emergency response -- no normal booking action. */}
          {currentStructuredData.type === 'emergency' && (
            <div className="card emergency-card" role="alert">
              <div className="card-title">Potential Medical Emergency</div>
              <p>Please call 911 now or go to the nearest emergency department.</p>
              <strong>Do not wait for an appointment or benefits check.</strong>
            </div>
          )}

          {/* Provider List Card */}
          {currentStructuredData.type === 'find_innetwork_providers' && Array.isArray(currentStructuredData.data) && (
            <div className="card">
              <div className="card-title">🩺 In-Network Specialists Found</div>
              <div className="providers-grid">
                {currentStructuredData.data.map((prov) => (
                  <div key={prov.provider_id} className="provider-item">
                    <div className="provider-name">{prov.name}</div>
                    <div className="provider-address">{prov.address} ({prov.city})</div>
                    {prov.is_optum && <span className="optum-badge">Optum In-Network</span>}
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Cost Breakdown Card */}
          {currentStructuredData.type === 'estimate_cost' && currentStructuredData.data && (
            <div className="card">
              <div className="card-title">💰 Estimated Cost Breakdown</div>
              <p style={{ fontSize: '0.875rem', color: 'var(--uhc-text-secondary)' }}>
                Procedure: <strong>{currentStructuredData.data.procedure_code}</strong>
              </p>
              <div className="cost-split-grid">
                <div className="cost-box member">
                  <div className="cost-label">Member Pays</div>
                  <div className="cost-amount">${currentStructuredData.data.member_pays?.toFixed(2)}</div>
                  <span style={{ fontSize: '0.75rem', color: '#991b1b' }}>Out of Pocket</span>
                </div>
                <div className="cost-box insurer">
                  <div className="cost-label">Insurer Pays</div>
                  <div className="cost-amount">${currentStructuredData.data.insurer_pays?.toFixed(2)}</div>
                  <span style={{ fontSize: '0.75rem', color: '#166534' }}>Covered by Plan</span>
                </div>
              </div>
            </div>
          )}

          {/* Booking Confirmation Card */}
          {currentStructuredData.type === 'book_appointment' && currentStructuredData.data && currentStructuredData.data.status === 'scheduled' && (
            <div className="card booking-card">
              <div className="card-title" style={{ color: '#065f46' }}>
                ✅ Appointment Confirmed!
              </div>
              <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
                <div className="booking-detail-row">
                  <span>Confirmation ID:</span>
                  <strong>#{currentStructuredData.data.appointment_id}</strong>
                </div>
                <div className="booking-detail-row">
                  <span>Provider:</span>
                  <strong>{currentStructuredData.data.confirmation_details?.provider_name}</strong>
                </div>
                <div className="booking-detail-row">
                  <span>Date & Time:</span>
                  <strong>{new Date(currentStructuredData.data.confirmation_details?.datetime).toLocaleString()}</strong>
                </div>
              </div>
            </div>
          )}

          {currentStructuredData.type === 'book_appointment' && currentStructuredData.data && currentStructuredData.data.status !== 'scheduled' && (
            <div className="card booking-pending-card" role="status">
              <div className="card-title">Appointment ready for confirmation</div>
              <p>Please explicitly confirm the selected appointment before it is booked.</p>
              <p>Provider selection: {currentStructuredData.data.pending_booking?.provider_id || 'selected provider'}</p>
              <p>Slot selection: {currentStructuredData.data.pending_booking?.slot_id || 'selected time'}</p>
            </div>
          )}

          {/* Open Slots List */}
          {currentStructuredData.type === 'get_available_slots' && Array.isArray(currentStructuredData.data) && (
            <div className="card">
              <div className="card-title">📅 Available Appointment Slots</div>
              <div className="slots-flex">
                {currentStructuredData.data.map((slot) => (
                  <div key={slot.slot_id} className="slot-pill">
                    {new Date(slot.datetime).toLocaleString([], {
                      weekday: 'short', month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit'
                    })}
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Coverage Details Card */}
          {currentStructuredData.type === 'check_coverage' && currentStructuredData.data && (
            <div className="card">
              <div className="card-title">📋 Coverage & Plan Rules</div>
              <div className="coverage-badge-row">
                <span className={`cov-tag ${currentStructuredData.data.is_covered ? 'covered' : ''}`}>
                  {currentStructuredData.data.is_covered ? '✓ Covered' : '✕ Not Covered'}
                </span>
                {currentStructuredData.data.requires_preauth && (
                  <span className="cov-tag preauth">⚠️ Pre-authorization Required</span>
                )}
              </div>
              <p style={{ fontSize: '0.9rem', marginTop: '6px' }}>
                <strong>{currentStructuredData.data.description}</strong> ({currentStructuredData.data.procedure_code})
              </p>
              <p style={{ fontSize: '0.85rem', color: 'var(--uhc-text-secondary)', marginTop: '4px' }}>
                Cost Sharing: {currentStructuredData.data.copay_amount ? `$${currentStructuredData.data.copay_amount} Copay` : `${currentStructuredData.data.coinsurance_pct}% Coinsurance`}
              </p>
            </div>
          )}
        </section>
      )}

      {/* Full Conversation History Transcript */}
      <section className="transcript-section">
        <h2 className="transcript-header">💬 Conversation History</h2>
        <div className="chat-history">
          {transcript.length === 0 ? (
            <p style={{ fontStyle: 'italic', color: 'var(--uhc-text-muted)', fontSize: '0.875rem' }}>
              Your conversation will appear here. Press the mic button to get started.
            </p>
          ) : (
            transcript.map((msg, idx) => (
              <div
                key={idx}
                className={`chat-bubble ${msg.role} ${msg.isVerification ? 'de-emphasized' : ''}`}
              >
                <div style={{ fontWeight: 600, fontSize: '0.75rem', marginBottom: '4px', opacity: 0.8 }}>
                  {msg.role === 'user' ? 'You' : 'Voice Agent'}
                </div>
                {msg.text}
              </div>
            ))
          )}
          <div ref={chatEndRef} />
        </div>
      </section>
    </div>
  );
}
