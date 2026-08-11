import { formatDateTime } from '../utils/formatters';

export default function SlotPicker({ data, onSelect }) {
  if (!Array.isArray(data)) return null;
  return (
    <section className="result-card slot-result">
      <div className="card-header-row"><div><span className="eyebrow">Appointment times</span><h2>Choose a time</h2></div><span className="muted-label">Selecting does not book</span></div>
      <div className="slot-grid">
        {data.map((slot) => (
          <button type="button" key={slot.slot_id} className="slot-button" onClick={() => onSelect(slot.slot_id)}>
            <strong>{formatDateTime(slot.datetime)}</strong><span>Select this time</span>
          </button>
        ))}
      </div>
      {data.length === 0 && <p className="empty-state">No open times are available right now.</p>}
    </section>
  );
}
