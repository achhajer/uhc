export default function ErrorBanner({ message, onDismiss }) {
  if (!message) return null;
  return (
    <div className="error-banner" role="alert">
      <div><strong>Something needs attention</strong><span>{message}</span></div>
      <button type="button" className="icon-button" onClick={onDismiss} aria-label="Dismiss error">×</button>
    </div>
  );
}
