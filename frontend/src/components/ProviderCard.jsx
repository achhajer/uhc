export default function ProviderCard({ provider, onSelect }) {
  return (
    <article className="provider-card">
      <div className="provider-topline">
        <div>
          <h3>{provider.name}</h3>
          <p>{provider.specialty}</p>
        </div>
        {provider.is_optum && <span className="optum-badge">Optum</span>}
      </div>
      <p className="provider-address">{provider.address}<br />{provider.city}</p>
      <div className="badge-row"><span className="network-badge">✓ In network</span>{provider.is_optum && <span className="small-optum">Optum</span>}</div>
      <button type="button" className="secondary-button full-width" onClick={() => onSelect(provider.provider_id)}>
        View available times
      </button>
    </article>
  );
}
