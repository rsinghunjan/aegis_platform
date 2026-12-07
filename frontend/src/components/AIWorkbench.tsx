import { FormEvent, useState } from "react";
import { aegisApi, AIAnswer, KnowledgeAction } from "../api/client";

export function AIWorkbench() {
  const [tenantId, setTenantId] = useState("");
  const [document, setDocument] = useState("");
  const [query, setQuery] = useState("");
  const [answer, setAnswer] = useState<AIAnswer | null>(null);
  const [status, setStatus] = useState("");
  const [error, setError] = useState("");
  const [goal, setGoal] = useState("");
  const [budget, setBudget] = useState("0");
  const [runId, setRunId] = useState("");
  const [action, setAction] = useState<KnowledgeAction | null>(null);
  const [reason, setReason] = useState("");
  const [busy, setBusy] = useState(false);

  async function ingest(event: FormEvent) {
    event.preventDefault();
    setError("");
    setStatus("");
    try {
      const result = await aegisApi.ingestKnowledge(tenantId, document);
      setStatus(
        `Indexed ${result.chunks_indexed} chunk(s) as ${result.document_id} using ${result.embedding_provider}.`,
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  }

  async function ask(event: FormEvent) {
    event.preventDefault();
    setError("");
    setAnswer(null);
    setBusy(true);
    try {
      setAnswer(await aegisApi.answerAI(tenantId, query));
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  async function createAction(event: FormEvent) {
    event.preventDefault();
    if (!answer) return;
    setBusy(true);
    setError("");
    try {
      const created = await aegisApi.createKnowledgeAction(
        tenantId, answer.request_id, goal, Number(budget),
      );
      setRunId(created.run_id);
      setAction(await aegisApi.getKnowledgeAction(tenantId, created.run_id));
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  async function refreshAction() {
    setBusy(true);
    setError("");
    try {
      setAction(await aegisApi.getKnowledgeAction(tenantId, runId));
    } catch (err) {
      setAction(null);
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  async function dispatchAction(resume: boolean) {
    setBusy(true);
    setError("");
    try {
      await aegisApi.dispatchKnowledgeAction(tenantId, runId, resume);
      setStatus("Queued. Refresh to see the plan and any pending approval.");
      setAction(await aegisApi.getKnowledgeAction(tenantId, runId));
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  async function decideAction(approvalId: string, decision: "approve" | "deny") {
    setBusy(true);
    setError("");
    try {
      await aegisApi.decideKnowledgeAction(tenantId, approvalId, decision, reason);
      setAction(await aegisApi.getKnowledgeAction(tenantId, runId));
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  return (
    <section aria-label="AI workflow workbench">
      <h2>Knowledge and AI workflow</h2>
      <label>
        Tenant ID:
        <input
          value={tenantId}
          onChange={(event) => {
            setTenantId(event.target.value);
            setAnswer(null);
            setAction(null);
            setRunId("");
          }}
          disabled={busy}
          required
        />
      </label>
      <form onSubmit={ingest}>
        <label>
          Knowledge document:
          <textarea
            value={document}
            onChange={(event) => setDocument(event.target.value)}
            maxLength={64000}
            required
          />
        </label>
        <button type="submit" disabled={busy || !tenantId || !document}>
          Index document
        </button>
      </form>
      <form onSubmit={ask}>
        <label>
          Question:
          <textarea
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            maxLength={8000}
            required
          />
        </label>
        <button type="submit" disabled={busy || !tenantId || !query}>
          Ask with retrieved context
        </button>
      </form>
      {status && <p role="status">{status}</p>}
      {error && <p role="alert">{error}</p>}
      {answer && (
        <div>
          <h3>Answer</h3>
          <p>{answer.answer}</p>
          <p>
            {answer.provider} / {answer.model}; {answer.input_tokens} input tokens,{" "}
            {answer.output_tokens} output tokens; {answer.latency_ms.toFixed(1)} ms
          </p>
          <h4>Sources</h4>
          <ul>
            {answer.citations.map((citation) => (
              <li key={`${citation.document_id}:${citation.chunk_index}`}>
                {citation.document_id}, chunk {citation.chunk_index} (score{" "}
                {citation.score.toFixed(3)})
              </li>
            ))}
          </ul>
          {answer.citations.length > 0 && (
            <form onSubmit={createAction}>
              <p>
                Link a user-specified action to this answer. Citations are not
                proof that the answer or action is correct.
              </p>
              <label>
                Follow-up goal or JSON plan:
                <textarea value={goal} onChange={(event) => setGoal(event.target.value)} maxLength={8000} required />
              </label>
              <label>
                Budget (USD):
                <input type="number" min="0" max="1000000000" step="any" value={budget} onChange={(event) => setBudget(event.target.value)} required />
              </label>
              <button type="submit" disabled={busy || !goal.trim() || !budget}>
                Create governed action
              </button>
            </form>
          )}
        </div>
      )}
      <section aria-label="Knowledge action review">
        <h3>Knowledge action review</h3>
        <label>
          Run ID:
          <input value={runId} onChange={(event) => { setRunId(event.target.value); setAction(null); }} disabled={busy} />
        </label>
        <button type="button" onClick={refreshAction} disabled={busy || !tenantId || !runId}>Load or refresh</button>
        {action && (
          <div>
            <p>Status: {action.run.status}</p>
            <p>Answer {action.knowledge.request_id}; SHA-256 {action.knowledge.response_sha256}</p>
            <ul>
              {action.knowledge.citations.map((citation) => (
                <li key={`${citation.document_id}:${citation.chunk_index}`}>
                  {citation.document_id}, chunk {citation.chunk_index}
                </li>
              ))}
            </ul>
            {action.plan && (
              <div>
                <h4>Plan for review</h4>
                {action.plan.steps.map((step) => (
                  <div key={step.step_id}>
                    <p>{step.tool_name}</p>
                    <pre>{JSON.stringify({ input: step.input, acceptance: step.acceptance_criteria }, null, 2)}</pre>
                  </div>
                ))}
              </div>
            )}
            {action.run.status === "PENDING" && !action.plan && (
              <button type="button" disabled={busy} onClick={() => dispatchAction(false)}>Queue planning</button>
            )}
            {action.approvals.length > 0 && (
              <label>
                Decision reason:
                <input value={reason} onChange={(event) => setReason(event.target.value)} />
              </label>
            )}
            {action.approvals.map((approval) => (
              <div key={approval.approval_id}>
                <p>Review {approval.tool_name} (step {approval.step_id})</p>
                <button type="button" disabled={busy} onClick={() => decideAction(approval.approval_id, "approve")}>Approve</button>
                <button type="button" disabled={busy} onClick={() => decideAction(approval.approval_id, "deny")}>Deny</button>
              </div>
            ))}
            {action.run.status === "PENDING" && action.plan && (
              <button type="button" disabled={busy} onClick={() => dispatchAction(true)}>Queue resume</button>
            )}
          </div>
        )}
      </section>
    </section>
  );
}
