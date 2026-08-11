import TranscriptReview from './TranscriptReview';

export default function VoiceControls({
  isListening,
  isProcessing,
  isSpeaking,
  supported,
  liveTranscript,
  speechError,
  reviewTranscript,
  textValue,
  onTextChange,
  onTextSubmit,
  onStartListening,
  onStopListening,
  onSendReview,
  onEditReview,
  onRetryReview,
}) {
  return (
    <section className="interaction-card">
      <div className="interaction-topline">
        <div>
          <span className="eyebrow">Talk or type</span>
          <h2>{isProcessing ? 'Checking your benefits…' : isSpeaking ? 'Assistant speaking' : isListening ? 'Listening now' : 'How can we help?'}</h2>
        </div>
        <span className={`connection-badge ${supported ? 'ready' : 'limited'}`}>
          {supported ? 'Voice ready' : 'Type fallback'}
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
          <strong>{isListening ? 'Speak your question' : isSpeaking ? 'You can interrupt at any time' : 'Use the microphone or type below'}</strong>
          <span>{isListening ? 'When you finish, review the words before sending.' : 'Your verification details are never shown in the transcript.'}</span>
        </div>
      </div>

      {liveTranscript && (
        <div className="live-transcript" aria-live="polite">
          <span className="eyebrow">Live transcript</span>
          <p>{/^\d{4}$/.test(liveTranscript.trim()) ? 'Verification information captured' : liveTranscript}</p>
        </div>
      )}

      {speechError && <p className="inline-error" role="status">{speechError}</p>}

      {reviewTranscript ? (
        <TranscriptReview
          text={reviewTranscript}
          onSend={onSendReview}
          onEdit={onEditReview}
          onRetry={onRetryReview}
        />
      ) : (
        <form className="text-composer" onSubmit={onTextSubmit}>
          <label htmlFor="message-input" className="sr-only">Type a message</label>
          <input
            id="message-input"
            value={textValue}
            onChange={(event) => onTextChange(event.target.value)}
            placeholder="Type a question if you prefer…"
            disabled={isListening || isProcessing}
          />
          <button type="submit" className="primary-button" disabled={!textValue.trim() || isListening || isProcessing}>Send</button>
        </form>
      )}
    </section>
  );
}
