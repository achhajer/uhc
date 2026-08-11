export default function ProcedureClarificationCard({ data }) {
  const options = data?.options || [];
  return (
    <section className="result-card clarification-card">
      <span className="eyebrow">One detail needed</span>
      <h2>Which procedure should we check?</h2>
      <p>The assistant will not guess a body part or service. You can answer in your own words.</p>
      {options.length > 0 && (
        <div className="option-list" aria-label="Possible procedures">
          {options.map((option) => <span key={option.procedure_code} className="option-chip">{option.description}</span>)}
        </div>
      )}
    </section>
  );
}
