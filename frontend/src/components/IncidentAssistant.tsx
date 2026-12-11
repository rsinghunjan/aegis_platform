import { FormEvent, useState } from "react";
import { aegisApi, IncidentEvidenceTimeline, IncidentInvestigation } from "../api/client";

export function IncidentAssistant({ tenantId }: { tenantId: string }) {
  const [incident, setIncident] = useState("");
  const [result, setResult] = useState<IncidentInvestigation | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [timeline, setTimeline] = useState<IncidentEvidenceTimeline | null>(null);
  const [timelineError, setTimelineError] = useState("");
  const [timelineBusy, setTimelineBusy] = useState(false);

  async function loadTimeline() {
    setTimeline(null);
    setTimelineError("");
    setTimelineBusy(true);
    try {
      setTimeline(await aegisApi.getIncidentEvidence(tenantId));
    } catch (err) {
      setTimelineError(err instanceof Error ? err.message : String(err));
    } finally {
      setTimelineBusy(false);
    }
  }

  async function investigate(event: FormEvent) {
    event.preventDefault();
    setResult(null);
    setError("");
    setBusy(true);
    try {
      setResult(await aegisApi.investigateIncident(tenantId, incident));
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  return (
    <section aria-label="Incident assistant">
      <h2>Incident assistant</h2>
      <p>
        Advisory only. Review all evidence and recommendations before acting.
        The investigation does not inspect live systems or execute changes.
        Do not submit secrets or sensitive data without appropriate provider controls.
      </p>
      <form onSubmit={investigate}>
        <label>
          Incident report:
          <textarea value={incident} onChange={(event) => {
            setIncident(event.target.value);
            setResult(null);
            setError("");
          }}
            maxLength={8000} disabled={busy} required />
        </label>
        <button type="submit" disabled={busy || !incident.trim()}>
          {busy ? "Investigating..." : "Investigate"}
        </button>
      </form>
      <h3>Read-only telemetry snapshot</h3>
      <p>
        The snapshot is separate from the investigation and is not sent to the model.
        Log content is untrusted and may contain sensitive data.
      </p>
      <button type="button" disabled={timelineBusy} onClick={loadTimeline}>
        {timelineBusy ? "Loading evidence..." : "Load evidence timeline"}
      </button>
      {timelineError && <p role="alert">{timelineError}</p>}
      {timeline && (
        <div>
          <p>Namespace {timeline.namespace}; collected {timeline.collected_at}.</p>
          {timeline.truncated && <p role="status">Results may be truncated.</p>}
          {timeline.events.length === 0 ? <p>No evidence returned.</p> : (
            <ol>
              {timeline.events.map((event, index) => (
                <li key={`${event.kind}:${event.observed_at}:${index}`}>
                  <time>{event.observed_at}</time> {event.kind}: {event.summary}
                </li>
              ))}
            </ol>
          )}
        </div>
      )}
      {error && <p role="alert">{error}</p>}
      {result && (
        <div>
          <p>Request: {result.request_id}</p>
          {result.status === "insufficient_evidence" ? (
            <p role="status">No sources were retrieved. Add relevant tenant knowledge and try again.</p>
          ) : (
            <>
              <h3>Investigation for human review</h3>
              <p>Hypotheses, uncertainty, and next steps are model-generated and may be incorrect.</p>
              <p style={{ whiteSpace: "pre-wrap" }}>{result.investigation}</p>
            </>
          )}
          <h3>Retrieved source references</h3>
          <p>Retrieval and reference checks do not establish that a source supports a claim.</p>
          <ol>
            {result.citations.map((citation, index) => (
              <li key={`${citation.document_id}:${citation.chunk_index}`}>
                Document {citation.document_id}, chunk {citation.chunk_index}
                {result.source_texts?.[index] && (
                  <p style={{ whiteSpace: "pre-wrap" }}>{result.source_texts[index]}</p>
                )}
              </li>
            ))}
          </ol>
          <p>
            Referenced source numbers: {result.evaluation.cited_source_numbers.join(", ") || "none"}.
            {" "}Out-of-range references: {result.evaluation.invalid_source_numbers.join(", ") || "none"}.
          </p>
          <p>
            Lexical grounding: {result.evaluation.lexical_grounding === null
              ? "not available"
              : result.evaluation.lexical_grounding.grounded ? "passed" : "not passed"}.
            This heuristic does not verify factual or remediation correctness.
          </p>
        </div>
      )}
    </section>
  );
}
