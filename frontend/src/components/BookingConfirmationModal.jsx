import { formatDateTime } from '../utils/formatters';

export default function BookingConfirmationModal({ booking, onConfirm, onChangeTime, onCancel, busy }) {
  if (!booking) return null;
  return (
    <div className="modal-backdrop" role="presentation">
      <section className="booking-modal" role="dialog" aria-modal="true" aria-labelledby="confirm-title">
        <div className="modal-header"><span className="eyebrow">Final step</span><h2 id="confirm-title">Confirm appointment</h2></div>
        <div className="confirmation-details">
          <strong>{booking.provider_name || 'Selected provider'}</strong>
          <span>{booking.slot_datetime ? formatDateTime(booking.slot_datetime) : 'Selected time'}</span>
          <span>Visit type · {booking.procedure_code || 'Specialist office visit'}</span>
        </div>
        <p className="modal-copy">Selecting confirm will create the appointment. No appointment has been created yet.</p>
        <div className="modal-actions">
          <button type="button" className="primary-button" onClick={onConfirm} disabled={busy}>{busy ? 'Confirming…' : 'Confirm appointment'}</button>
          <button type="button" className="secondary-button" onClick={onChangeTime} disabled={busy}>Change time</button>
          <button type="button" className="text-button" onClick={onCancel} disabled={busy}>Cancel</button>
        </div>
      </section>
    </div>
  );
}
