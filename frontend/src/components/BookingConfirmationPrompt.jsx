import { formatDateTime } from '../utils/formatters';

export default function BookingConfirmationPrompt({ booking }) {
  if (!booking) return null;

  return (
    <section className="result-card booking-prompt-card" aria-live="polite">
      <span className="result-icon">?</span>
      <div>
        <span className="eyebrow">Final confirmation</span>
        <h2>Say “yes” to book this appointment</h2>
        <div className="confirmation-details compact-details">
          <strong>{booking.provider_name || 'Selected provider'}</strong>
          <span>{booking.slot_datetime ? formatDateTime(booking.slot_datetime) : 'Selected time'}</span>
          <span>Visit type · {booking.procedure_code || 'Specialist office visit'}</span>
        </div>
        <p className="card-note">Nothing has been booked yet. Say “yes” to give final confirmation, or say “change the time” or “cancel.”</p>
      </div>
    </section>
  );
}
