export default function Header() {
  return (
    <header className="app-header">
      <div className="brand-mark" aria-hidden="true">UHC</div>
      <div className="brand-copy">
        <p className="eyebrow">Member benefits assistant</p>
        <h1>Benefits &amp; Coverage</h1>
        <p>Voice-first help for coverage, cost, and care scheduling.</p>
      </div>
      <div className="header-status"><span className="status-dot" /> Prototype workspace</div>
    </header>
  );
}
