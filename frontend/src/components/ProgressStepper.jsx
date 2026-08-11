const steps = [
  ['verify', 'Verify'],
  ['understand_need', 'Understand need'],
  ['coverage', 'Check benefits'],
  ['choose_provider', 'Choose provider'],
  ['pick_time', 'Pick time'],
  ['confirm', 'Confirm'],
  ['complete', 'Complete'],
];

export default function ProgressStepper({ currentStep = 'verify', authenticated = false }) {
  const activeIndex = currentStep === 'emergency'
    ? -1
    : Math.max(0, steps.findIndex(([value]) => value === currentStep));
  return (
    <section className="progress-panel" aria-label="Conversation progress">
      <div className="section-heading compact">
        <div>
          <span className="eyebrow">Workflow</span>
          <h2>{currentStep === 'emergency' ? 'Immediate attention' : 'Your next step'}</h2>
        </div>
        <span className="step-caption">{authenticated ? 'Member verified' : 'Verification required'}</span>
      </div>
      <ol className="stepper">
        {steps.map(([value, label], index) => (
          <li key={value} className={`${index === activeIndex ? 'active' : ''} ${index < activeIndex ? 'done' : ''}`}>
            <span className="step-number">{index < activeIndex ? '✓' : index + 1}</span>
            <span>{label}</span>
          </li>
        ))}
      </ol>
    </section>
  );
}
