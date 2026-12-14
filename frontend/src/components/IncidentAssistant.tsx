import { FormEvent, useState } from "react";
import { aegisApi, IncidentInvestigation } from "../api/client";
import { KnowledgeActionReview } from "./KnowledgeActionReview";

export function IncidentAssistant({ tenantId }: { tenantId: string }) {
  const [incident, setIncident] = useState("");
  const [result, setResult] = useState<IncidentInvestigation | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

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
        Investigation does not inspect live systems or execute changes.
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
            {result.citations.map((citation) => (
              <li key={`${citation.document_id}:${citation.chunk_index}`}>
                Document {citation.document_id}, chunk {citation.chunk_index}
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
          {result.status === "review_required" && result.citations.length > 0 && (
            <KnowledgeActionReview
              key={result.request_id}
              tenantId={tenantId}
              requestId={result.request_id}
            />
          )}
        </div>
      )}
    </section>
  );
}
