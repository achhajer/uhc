import { formatMoney } from '../utils/formatters';

export default function CoverageCard({ data }) {
  if (!data) return null;
  const covered = Boolean(data.is_covered);
  return (
    <section className="result-card coverage-card">
      <div className="card-header-row">
        <div><span className="eyebrow">Benefits result</span><h2>{data.description || data.procedure_code}</h2></div>
        <span className={`coverage-status ${covered ? 'covered' : 'not-covered'}`}>{covered ? 'Covered' : 'Not covered'}</span>
      </div>
      <div className="detail-grid">
        <div><span>Prior authorization</span><strong>{data.requires_preauth ? 'Required' : 'Not indicated'}</strong></div>
        <div><span>Cost sharing</span><strong>{data.cost_sharing_type === 'copay' ? `${formatMoney(data.copay_amount)} copay` : `${data.coinsurance_pct ?? '—'}% coinsurance`}</strong></div>
      </div>
      {data.requires_preauth && <p className="card-note">Your plan requires approval before this service is performed. The provider’s office would typically help with that process.</p>}
      <p className="disclaimer">Coverage information is based on prototype plan data and is not a guarantee of claim payment.</p>
    </section>
  );
}
