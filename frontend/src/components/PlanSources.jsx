function pageLabel(source) {
  const start = Number.isFinite(source?.page_start) ? source.page_start : null;
  const end = Number.isFinite(source?.page_end) ? source.page_end : start;
  if (start === null) return 'Plan document';
  if (end !== null && end !== start) return `Pages ${start}–${end}`;
  return `Page ${start}`;
}

export default function PlanSources({ ragUsed = false, sources = [] }) {
  if (!ragUsed) return null;

  const visibleSources = Array.isArray(sources) ? sources : [];
  const title = visibleSources[0]?.title || 'Active plan document';

  return (
    <section className="plan-sources result-card" aria-label="Plan sources">
      <div className="plan-sources-header">
        <div>
          <span className="eyebrow">Plan source</span>
          <h2>Based on your plan</h2>
        </div>
        <span className="plan-source-mark" aria-hidden="true">↗</span>
      </div>
      {visibleSources.length > 0 ? (
        <>
          <p className="plan-sources-title">{title}</p>
          <ul className="plan-source-list">
            {visibleSources.map((source, index) => (
              <li className="plan-source-item" key={`${source.document_id || 'document'}-${source.section || index}-${source.page_start || 'na'}`}>
                <span className="plan-source-icon" aria-hidden="true">§</span>
                <span className="plan-source-copy">
                  <strong>{source.section || 'Plan document'}</strong>
                  <small>{pageLabel(source)}</small>
                </span>
              </li>
            ))}
          </ul>
        </>
      ) : (
        <p className="plan-sources-empty">
          Detailed plan source information is unavailable for this answer.
        </p>
      )}
    </section>
  );
}
