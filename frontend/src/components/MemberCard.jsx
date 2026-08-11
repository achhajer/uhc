export default function MemberCard({ member }) {
  if (!member) return null;
  const initial = member.name?.charAt(0) || 'M';
  return (
    <section className="member-card" aria-label="Verified member">
      <div className="member-avatar">{initial}</div>
      <div className="member-copy">
        <span className="card-kicker">Verified member</span>
        <h2>{member.name || 'Member'}</h2>
        <p>{member.plan_name || 'Plan information available'} · {member.preferred_city || 'Preferred city unavailable'}</p>
      </div>
      <span className="verified-pill">Verified</span>
    </section>
  );
}
