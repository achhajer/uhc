import { displayTranscriptText } from '../utils/formatters';

export default function VoiceControls({
  isListening,
  isProcessing,
  isSpeaking,
  supported,
  liveTranscript,
  speechError,
  onStartListening,
  onStopListening,
}) {
  return (
    <section className="interaction-card">
      <div className="interaction-topline">
        <div>
          <span className="eyebrow">Voice assistant</span>
          <h2>{isProcessing ? 'Checking your benefits…' : isSpeaking ? 'Assistant speaking' : isListening ? 'Listening now' : 'How can we help?'}</h2>
        </div>
        <span className={`connection-badge ${supported ? 'ready' : 'limited'}`}>
          {supported ? 'Voice ready' : 'Voice unavailable'}
        </span>
      </div>

      <div className="voice-stage">
        <button
          type="button"
          className={`mic-button ${isListening ? 'active' : ''}`}
          onClick={isListening ? onStopListening : onStartListening}
          disabled={!supported || isProcessing}
          aria-label={isListening ? 'Stop listening' : 'Start listening'}
          title={supported ? (isListening ? 'Stop listening' : 'Start listening') : 'Voice recognition is unavailable'}
        >
          <span className="mic-glyph">{isListening ? '■' : '●'}</span>
        </button>
        <div className="voice-status">
          <strong>{isListening ? 'Speak naturally' : isSpeaking ? 'You can interrupt at any time' : 'Tap the microphone to speak'}</strong>
          <span>{isListening ? 'Your message sends automatically when you finish speaking.' : 'There is no transcript approval step. Just speak and continue.'}</span>
        </div>
      </div>

      {liveTranscript && (
        <div className="live-transcript" aria-live="polite">
          <span className="eyebrow">Listening</span>
          <p>{displayTranscriptText(liveTranscript)}</p>
        </div>
      )}

      {speechError && <p className="inline-error" role="status">{speechError}</p>}
      {!supported && <p className="inline-error" role="status">Voice recognition is unavailable in this browser. Please open the assistant in a supported browser.</p>}
    </section>
  );
}
