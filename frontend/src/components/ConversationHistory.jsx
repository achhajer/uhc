import { useEffect, useRef } from 'react';

export default function ConversationHistory({ transcript }) {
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
        {transcript.length === 0 && <p className="empty-state">Your conversation will appear here after your first message.</p>}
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
