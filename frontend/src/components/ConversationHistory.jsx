import { useEffect, useRef } from 'react';

const STARTER_PROMPTS = [
  { label: 'Check coverage', detail: 'Ask about a procedure', text: 'Is my knee MRI covered?' },
  { label: 'Find a specialist', detail: 'Search in-network care', text: 'Find an in-network cardiologist' },
  { label: 'Estimate my cost', detail: 'See an expected cost', text: 'What will my visit cost?' },
];

export default function ConversationHistory({ transcript, onQuickPrompt }) {
  const messageEndRef = useRef(null);
  useEffect(() => {
    messageEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [transcript]);
  return (
    <section className="history-card">
      <div className="section-heading">
        <div><span className="eyebrow">Conversation</span><h2>Recent messages</h2></div>
        <span className="muted-label">Private verification details hidden</span>
      </div>
      <div className="chat-history" aria-live="polite">
        {transcript.length === 0 && (
          <div className="conversation-empty">
            <div className="conversation-empty-intro">
              <span className="conversation-empty-mark" aria-hidden="true">✦</span>
              <div>
                <span className="eyebrow">Ready when you are</span>
                <h3>Start a conversation</h3>
                <p>Speak naturally, or choose a starter question below.</p>
              </div>
            </div>
            <div className="starter-prompt-grid" aria-label="Starter questions">
              {STARTER_PROMPTS.map((prompt) => (
                <button
                  key={prompt.label}
                  type="button"
                  className="starter-prompt"
                  onClick={() => onQuickPrompt?.(prompt.text)}
                >
                  <span className="starter-prompt-icon" aria-hidden="true">↗</span>
                  <span>
                    <strong>{prompt.label}</strong>
                    <small>{prompt.detail}</small>
                  </span>
                </button>
              ))}
            </div>
          </div>
        )}
        {transcript.map((message, index) => (
          <article key={`${message.role}-${index}`} className={`chat-bubble ${message.role} ${message.isVerification ? 'verification' : ''}`}>
            <span className="message-label">{message.role === 'user' ? 'You' : 'Voice assistant'}</span>
            <p>{message.text}</p>
          </article>
        ))}
        <div ref={messageEndRef} />
      </div>
    </section>
  );
}
