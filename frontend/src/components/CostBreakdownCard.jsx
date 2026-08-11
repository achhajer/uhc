import { formatMoney } from '../utils/formatters';

export default function CostBreakdownCard({ data }) {
  if (!data) return null;
  return (
    <section className="result-card cost-card">
      <div className="card-header-row">
        <div><span className="eyebrow">Estimate only</span><h2>Estimated member responsibility</h2></div>
        <span className="estimate-badge">Prototype estimate</span>
      </div>
      <div className="cost-total">{formatMoney(data.member_pays)}</div>
      <p className="muted-copy">Estimated allowed / typical service cost: {formatMoney(data.estimated_total_cost)}</p>
      <div className="detail-grid three-up">
        <div><span>Deductible remaining before</span><strong>{formatMoney(data.deductible_remaining_before)}</strong></div>
        <div><span>Deductible applied</span><strong>{formatMoney(data.deductible_applied)}</strong></div>
        <div><span>Plan responsibility</span><strong>{formatMoney(data.insurer_pays)}</strong></div>
      </div>
      <div className="cost-split"><span>Member responsibility</span><strong>{formatMoney(data.member_pays)}</strong></div>
      <p className="card-note">{data.oop_max_impact || 'This estimate does not reach the out-of-pocket maximum.'}</p>
      <p className="disclaimer">Final cost may differ based on the provider’s contracted rate and claim processing.</p>
    </section>
  );
}
