import ProviderCard from './ProviderCard';

export default function ProviderList({ providers, onSelect }) {
  if (!Array.isArray(providers)) return null;
  return (
    <section className="result-card provider-result">
      <div className="card-header-row"><div><span className="eyebrow">Provider directory</span><h2>In-network specialists</h2></div><span className="muted-label">Optum shown separately</span></div>
      <div className="provider-grid">
        {providers.map((provider) => <ProviderCard key={provider.provider_id} provider={provider} onSelect={onSelect} />)}
      </div>
      {providers.length === 0 && <p className="empty-state">No in-network providers were found for that search.</p>}
    </section>
  );
}
