import { FormEvent, useState } from "react";
import { aegisApi, KnowledgeAction } from "../api/client";

export function KnowledgeActionReview({
  tenantId,
  requestId,
}: {
  tenantId: string;
  requestId?: string;
}) {
  const [goal, setGoal] = useState("");
  const [budget, setBudget] = useState("0");
  const [runId, setRunId] = useState("");
  const [action, setAction] = useState<KnowledgeAction | null>(null);
  const [reason, setReason] = useState("");
  const [status, setStatus] = useState("");
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);

  async function createAction(event: FormEvent) {
    event.preventDefault();
    if (!requestId) return;
    setBusy(true);
    setError("");
    setStatus("");
    try {
      const created = await aegisApi.createKnowledgeAction(
        tenantId, requestId, goal, Number(budget),
      );
      setRunId(created.run_id);
      setStatus("Action created. No tool has been executed.");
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
    setStatus("");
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
    <section aria-label="Knowledge action review">
      <h3>Governed action review</h3>
      {requestId && (
        <form onSubmit={createAction}>
          <p>
            Specify a follow-up goal or plan after reviewing the sources and
            recommendation. Citations do not prove either is correct. Every tool
            step requires human approval.
          </p>
          <label>
            Follow-up goal or JSON plan:
            <textarea value={goal} onChange={(event) => setGoal(event.target.value)} maxLength={8000} disabled={busy || !!runId} required />
          </label>
          <label>
            Budget (USD):
            <input type="number" min="0" max="1000000000" step="any" value={budget} onChange={(event) => setBudget(event.target.value)} disabled={busy || !!runId} required />
          </label>
          <button type="submit" disabled={busy || !!runId || !tenantId || !goal.trim() || !budget}>
            Create governed action
          </button>
        </form>
      )}
      <label>
        Run ID:
        <input value={runId} onChange={(event) => { setRunId(event.target.value); setAction(null); setStatus(""); }} disabled={busy} />
      </label>
      <button type="button" onClick={refreshAction} disabled={busy || !tenantId || !runId}>Load or refresh</button>
      {status && <p role="status">{status}</p>}
      {error && <p role="alert">{error}</p>}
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
  );
}
