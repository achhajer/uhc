import { useCallback, useMemo, useRef, useState } from 'react';
import './App.css';
import Header from './components/Header';
import VoiceControls from './components/VoiceControls';
import ConversationHistory from './components/ConversationHistory';
import ErrorBanner from './components/ErrorBanner';
import EmergencyWarningCard from './components/EmergencyWarningCard';
import HandoffCard from './components/HandoffCard';
import ProcedureClarificationCard from './components/ProcedureClarificationCard';
import CoverageCard from './components/CoverageCard';
import CostBreakdownCard from './components/CostBreakdownCard';
import ProviderList from './components/ProviderList';
import SlotPicker from './components/SlotPicker';
import BookingConfirmationPrompt from './components/BookingConfirmationPrompt';
import BookingConfirmationCard from './components/BookingConfirmationCard';
import PlanSources from './components/PlanSources';
import {
  reportAudioTrace,
  reportClientLatency,
  selectProvider,
  selectSlot,
  streamMessage,
} from './services/api';
import { useSpeechRecognition } from './hooks/useSpeechRecognition';
import { useSpeechSynthesis } from './hooks/useSpeechSynthesis';
import { displayTranscriptText, isVerificationExchange } from './utils/formatters';

function newSessionId() {
  return window.crypto?.randomUUID?.() || `session-${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

function pendingFromResponse(data) {
  const structured = data?.structured_data;
  if (structured?.type === 'book_appointment' && structured.data?.status === 'confirmation_required') {
    return structured.data.pending_booking || null;
  }
  if (structured?.type === 'book_appointment' && structured.data?.status === 'scheduled') return null;
  if (data?.session_state?.pending_booking) {
    return {
      pending_booking: true,
      pending_booking_confirmed: Boolean(data.session_state.pending_booking_confirmed),
      provider_id: data.session_state.selected_provider_id,
      provider_name: data.session_state.selected_provider_name,
      slot_id: data.session_state.selected_slot_id,
      slot_datetime: data.session_state.selected_slot_datetime,
      procedure_code: data.session_state.procedure_code,
    };
  }
  if (data?.session_state && data.session_state.pending_booking === false) return null;
  return undefined;
}

export default function App() {
  const [sessionId] = useState(newSessionId);
  const [transcript, setTranscript] = useState([]);
  const [textValue, setTextValue] = useState('');
  const [member, setMember] = useState(null);
  const [structuredData, setStructuredData] = useState(null);
  const [ragUsed, setRagUsed] = useState(false);
  const [sources, setSources] = useState([]);
  const [pendingBooking, setPendingBooking] = useState(null);
  const [isProcessing, setIsProcessing] = useState(false);
  const [actionBusy, setActionBusy] = useState(false);
  const [error, setError] = useState('');

  const {
    isSpeaking,
    speak,
    cancel,
    startStreaming,
    appendStreamingChunk,
    finishStreaming,
  } = useSpeechSynthesis();
  const activeTurnAbortRef = useRef(null);

  const cancelActiveTurn = useCallback(() => {
    activeTurnAbortRef.current?.abort();
    activeTurnAbortRef.current = null;
    cancel('barge_in');
  }, [cancel]);

  const applyResponse = useCallback((data, clientContext = null, audioAlreadyStarted = false) => {
    setRagUsed(Boolean(data?.rag_used));
    setSources(Array.isArray(data?.sources) ? data.sources : []);
    const responseAtMs = Date.now();
    if (clientContext?.requestStartedAtMs && data?.turn_id) {
      const requestToFirstTextMs = responseAtMs - clientContext.requestStartedAtMs;
      reportClientLatency(
        sessionId,
        data.turn_id,
        'request_to_first_text_ms',
        requestToFirstTextMs,
        clientContext.inputMode,
      );
      if (clientContext.eosAtMs) {
        reportClientLatency(
          sessionId,
          data.turn_id,
          'eos_to_first_text_ms',
          responseAtMs - clientContext.eosAtMs,
          clientContext.inputMode,
        );
      }
    }
    if (data?.structured_data !== undefined) {
      setStructuredData(data.structured_data);
      if (data.structured_data?.type === 'member_card') setMember(data.structured_data);
    }
    const nextPending = pendingFromResponse(data);
    if (nextPending !== undefined) setPendingBooking(nextPending);
    if (data?.reply_text) {
      const assistantEntry = {
        role: 'assistant',
        text: displayTranscriptText(data.reply_text),
        isVerification: isVerificationExchange(data.reply_text),
      };
      setTranscript((previous) => {
        const lastIndex = previous.length - 1;
        const last = previous[lastIndex];
        if (last?.role === 'assistant' && last.streaming) {
          const next = [...previous];
          next[lastIndex] = assistantEntry;
          return next;
        }
        return [...previous, assistantEntry];
      });
      if (!audioAlreadyStarted) {
        speak(data.reply_text, data.audio_content, {
          sessionId,
          turnId: data.turn_id,
          onTrace: (trace) => {
            reportAudioTrace(sessionId, data.turn_id, trace, clientContext?.inputMode || 'typed');
          },
          onStart: (_provider, timing = {}) => {
            if (!clientContext?.requestStartedAtMs || !data?.turn_id) return;
            const audioStartedAtMs = timing.startedAtMs || Date.now();
            reportClientLatency(
              sessionId,
              data.turn_id,
              'request_to_first_audio_ms',
              audioStartedAtMs - clientContext.requestStartedAtMs,
              clientContext.inputMode,
            );
            reportClientLatency(
              sessionId,
              data.turn_id,
              'request_to_playback_start_ms',
              audioStartedAtMs - clientContext.requestStartedAtMs,
              clientContext.inputMode,
            );
            if (clientContext.eosAtMs) {
              reportClientLatency(
                sessionId,
                data.turn_id,
                'eos_to_first_audio_ms',
                audioStartedAtMs - clientContext.eosAtMs,
                clientContext.inputMode,
              );
              reportClientLatency(
                sessionId,
                data.turn_id,
                'eos_to_playback_start_ms',
                audioStartedAtMs - clientContext.eosAtMs,
                clientContext.inputMode,
              );
            }
          },
        });
      }
    }
  }, [sessionId, speak]);

  const sendUtterance = useCallback(async (rawText, inputContext = {}) => {
    const text = rawText.trim();
    if (!text || isProcessing) return;
    const requestStartedAtMs = Date.now();
    const inputMode = inputContext.inputMode || 'typed';
    const eosAtMs = inputContext.eosAtMs || null;
    setIsProcessing(true);
    setError('');
    setTranscript((previous) => [...previous, {
      role: 'user',
      text: displayTranscriptText(text),
      isVerification: isVerificationExchange(text),
    }]);
    const controller = new AbortController();
    activeTurnAbortRef.current = controller;
    const timeout = window.setTimeout(() => controller.abort(), 90_000);
    let streamingAudioStarted = false;
    let streamingAudioSupported = false;
    let streamingAudioReceived = false;
    let streamingTurnId = null;
    let streamedStructuredData;
    try {
      const data = await streamMessage(
        sessionId,
        text,
        controller.signal,
        (event) => {
          if (event.type === 'model_text_delta') {
            const delta = String(event.text || '');
            if (!delta) return;
            setTranscript((previous) => {
              const lastIndex = previous.length - 1;
              const last = previous[lastIndex];
              const previousStreamingText = (
                last?.role === 'assistant' && last.streaming
                  ? (last.streamingText || last.text)
                  : ''
              );
              const nextText = `${previousStreamingText}${delta}`;
              const nextEntry = {
                role: 'assistant',
                text: displayTranscriptText(nextText),
                isVerification: isVerificationExchange(nextText),
                streaming: true,
                streamingText: nextText,
              };
              if (last?.role === 'assistant' && last.streaming) {
                const next = [...previous];
                next[lastIndex] = nextEntry;
                return next;
              }
              return [...previous, nextEntry];
            });
          } else if (event.type === 'status' && event.status === 'tts_streaming') {
            streamingTurnId = event.turn_id || event.turnId || null;
            streamingAudioSupported = startStreaming(event.audio_mime_type || 'audio/ogg; codecs="opus"', {
              sessionId,
              turnId: streamingTurnId,
              onUnsupported: ({ reason, requestedMimeType }) => {
                reportAudioTrace(sessionId, streamingTurnId, {
                  trace_version: 1,
                  audio_transport: 'streaming_unavailable',
                  audio_mime_type: requestedMimeType,
                  audio_context_state: reason,
                }, inputMode);
              },
              onTrace: (trace) => {
                reportAudioTrace(sessionId, streamingTurnId, trace, inputMode);
              },
              onStart: (_provider, timing = {}) => {
                if (!streamingTurnId) return;
                const audioStartedAtMs = timing.startedAtMs || Date.now();
                reportClientLatency(
                  sessionId,
                  streamingTurnId,
                  'request_to_first_audio_ms',
                  audioStartedAtMs - requestStartedAtMs,
                  inputMode,
                );
                reportClientLatency(
                  sessionId,
                  streamingTurnId,
                  'request_to_playback_start_ms',
                  audioStartedAtMs - requestStartedAtMs,
                  inputMode,
                );
                if (eosAtMs) {
                  reportClientLatency(
                    sessionId,
                    streamingTurnId,
                    'eos_to_first_audio_ms',
                    audioStartedAtMs - eosAtMs,
                    inputMode,
                  );
                  reportClientLatency(
                    sessionId,
                    streamingTurnId,
                    'eos_to_playback_start_ms',
                    audioStartedAtMs - eosAtMs,
                    inputMode,
                  );
                }
                const trace = timing.trace || {};
                for (const [metric, value] of [
                  ['client_first_audio_startup_ms', trace.client_audio_startup_ms],
                  ['server_audio_to_speaker_ms', trace.server_audio_to_speaker_ms],
                  ['network_first_audio_ms', trace.network_first_audio_ms],
                  ['decode_first_chunk_ms', trace.decode_first_chunk_ms],
                  ['buffer_wait_before_play_ms', trace.buffer_wait_before_play_ms],
                  ['audio_context_resume_ms', trace.audio_context_resume_ms],
                  ['scheduling_wait_ms', trace.scheduling_wait_ms],
                ]) {
                  if (Number.isFinite(value)) {
                    reportClientLatency(sessionId, streamingTurnId, metric, value, inputMode);
                  }
                }
              },
            });
          } else if (event.type === 'audio_chunk') {
            if (streamingAudioSupported) {
              if (!streamingAudioReceived) {
                streamingAudioReceived = true;
                const audioChunkReceivedAtMs = Date.now();
                reportClientLatency(
                  sessionId,
                  streamingTurnId || event.turn_id,
                  'request_to_first_audio_chunk_received_ms',
                  audioChunkReceivedAtMs - requestStartedAtMs,
                  inputMode,
                );
                if (eosAtMs) {
                  reportClientLatency(
                    sessionId,
                    streamingTurnId || event.turn_id,
                    'eos_to_first_audio_chunk_received_ms',
                    audioChunkReceivedAtMs - eosAtMs,
                    inputMode,
                  );
                }
              }
              return appendStreamingChunk(event.audio_content, {
                sessionId,
                turnId: event.turn_id || streamingTurnId,
              }, {
                serverAudioCreatedAtMs: event.server_audio_created_at_ms,
                serverAudioCreatedMs: event.server_audio_created_ms,
              }).then((accepted) => {
                if (accepted) streamingAudioStarted = true;
              });
            }
          } else if (event.type === 'structured_data') {
            streamedStructuredData = event.data;
          }
        },
        requestStartedAtMs,
        eosAtMs,
        inputMode,
      );
      if (streamingAudioSupported) {
        finishStreaming({ sessionId, turnId: streamingTurnId });
      }
      if (!data) throw new Error('The benefits service returned an incomplete stream.');
      applyResponse(
        {
          ...data,
          structured_data: streamedStructuredData ?? data.structured_data,
        },
        { requestStartedAtMs, eosAtMs, inputMode },
        streamingAudioStarted,
      );
    } catch (requestError) {
      cancel();
      if (requestError?.name !== 'AbortError') {
        setError(requestError.message || 'The request could not be completed. Please try again.');
      }
    } finally {
      window.clearTimeout(timeout);
      if (activeTurnAbortRef.current === controller) activeTurnAbortRef.current = null;
      setIsProcessing(false);
    }
  }, [appendStreamingChunk, applyResponse, cancel, finishStreaming, isProcessing, sessionId, startStreaming]);

  // A completed voice transcript is submitted immediately. There is no
  // transcript approval step, including for the final spoken "yes".
  const speech = useSpeechRecognition({ onFinalTranscript: sendUtterance, onBargeIn: cancelActiveTurn });

  const handleTextSubmit = (event) => {
    event.preventDefault();
    const message = textValue.trim();
    if (!message) return;
    setTextValue('');
    sendUtterance(message);
  };

  const runAction = useCallback(async (action) => {
    if (actionBusy) return;
    setActionBusy(true);
    setError('');
    try {
      const data = await action();
      applyResponse(data);
    } catch (requestError) {
      setError(requestError.message || 'That action could not be completed. Please try again.');
    } finally {
      setActionBusy(false);
    }
  }, [actionBusy, applyResponse]);

  const handleProviderSelect = useCallback((providerId) => {
    runAction(() => selectProvider(sessionId, providerId));
  }, [runAction, sessionId]);

  const handleSlotSelect = useCallback((slotId) => {
    runAction(() => selectSlot(sessionId, slotId));
  }, [runAction, sessionId]);

  const activeCard = useMemo(() => {
    if (!structuredData) return null;
    switch (structuredData.type) {
      case 'emergency': return <EmergencyWarningCard />;
      case 'live_agent': return <HandoffCard />;
      case 'procedure_clarification': return <ProcedureClarificationCard data={structuredData.data} />;
      case 'check_coverage': return <CoverageCard data={structuredData.data} />;
      case 'estimate_cost': return <CostBreakdownCard data={structuredData.data} />;
      case 'find_innetwork_providers': return <ProviderList providers={structuredData.data} onSelect={handleProviderSelect} />;
      case 'get_available_slots': return <SlotPicker data={structuredData.data} onSelect={handleSlotSelect} />;
      case 'book_appointment':
        return structuredData.data?.status === 'scheduled'
          ? <BookingConfirmationCard data={structuredData.data} />
          : pendingBooking && <BookingConfirmationPrompt booking={pendingBooking} />;
      default: return null;
    }
  }, [handleProviderSelect, handleSlotSelect, pendingBooking, structuredData]);

  return (
    <div className="app-shell">
      <Header member={member} />
      <main className="app-main">
        <ErrorBanner
          message={error || speech.error}
          onDismiss={() => { setError(''); speech.clearError(); }}
        />
        <div className="workspace-grid">
          <section className="conversation-column">
            <VoiceControls
              isListening={speech.isListening}
              isProcessing={isProcessing || actionBusy}
              isSpeaking={isSpeaking}
              supported={speech.supported}
              liveTranscript={speech.liveTranscript}
              speechError={speech.error}
              textValue={textValue}
              onTextChange={setTextValue}
              onTextSubmit={handleTextSubmit}
              onStartListening={speech.start}
              onStopListening={speech.stop}
            />
            <section className="benefits-column" aria-label="Benefits details">
              <div className="benefits-content">
                {activeCard || (!ragUsed && (
                  <section className="context-empty">
                    <span className="eyebrow">Secure voice session</span>
                    <h2>Benefits details appear here</h2>
                    <p>Coverage, cost, and scheduling results will appear here.</p>
                    <span className="privacy-note">Verification details are masked.</span>
                  </section>
                ))}
                <PlanSources ragUsed={ragUsed} sources={sources} />
              </div>
              <p className="prototype-disclaimer">Prototype demo — benefit and scheduling data is simulated.</p>
            </section>
          </section>
          <aside className="messages-column">
            <ConversationHistory transcript={transcript} onQuickPrompt={sendUtterance} />
          </aside>
        </div>
      </main>
    </div>
  );
}
