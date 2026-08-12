export default function Header({ member }) {
  const initial = member?.name?.charAt(0) || 'M';

  return (
    <header className="app-header">
      <div className="brand-mark" aria-hidden="true">UHC</div>
      <div className="brand-copy">
        <p className="eyebrow">Member benefits assistant</p>
        <h1>Benefits &amp; Coverage</h1>
        <p>Voice-first help for coverage, cost, and care scheduling.</p>
      </div>
      {member ? (
        <div className="header-status header-member-status" aria-label={`Authenticated member ${member.name || 'Member'}`}>
          <span className="header-member-avatar">{initial}</span>
          <span className="header-member-copy">
            <strong>{member.name || 'Member'}</strong>
            <small><span className="status-dot" /> Authenticated</small>
          </span>
        </div>
      ) : (
        <div className="header-status"><span className="status-dot" /> Prototype workspace</div>
      )}
    </header>
  );
}
