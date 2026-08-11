import { formatDateTime } from '../utils/formatters';

export default function BookingConfirmationCard({ data }) {
  const details = data?.confirmation_details || {};
  return (
    <section className="result-card booking-complete-card">
      <span className="result-icon">✓</span>
      <div><span className="eyebrow">Appointment confirmed</span><h2>{details.provider_name || 'Your appointment'}</h2><p>{formatDateTime(details.datetime)}</p><strong>Confirmation {data?.appointment_id || 'available in your account'}</strong></div>
    </section>
  );
}
