export default function EmergencyWarningCard() {
  return (
    <section className="result-card emergency-card" role="alert">
      <span className="result-icon">!</span>
      <div>
        <span className="eyebrow">Immediate attention</span>
        <h2>Potential medical emergency</h2>
        <p>Call 911 now or go to the nearest emergency department. Do not wait for an appointment or benefits check.</p>
      </div>
    </section>
  );
}
