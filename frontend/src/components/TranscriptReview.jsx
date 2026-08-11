export default function TranscriptReview({ text, onSend, onEdit, onRetry }) {
  return (
    <div className="review-panel">
      <span className="eyebrow">Review before sending</span>
      <p className="review-text">“{/^\d{4}$/.test(text.trim()) ? 'Verification information captured' : text}”</p>
      <div className="review-actions">
        <button type="button" className="primary-button" onClick={onSend}>Send</button>
        <button type="button" className="secondary-button" onClick={onEdit}>Edit</button>
        <button type="button" className="text-button" onClick={onRetry}>Retry</button>
      </div>
    </div>
  );
}
