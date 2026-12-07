import { useEffect, useState } from "react";
import { aegisApi, ApprovalReview, ApprovalSummary } from "../api/client";

const PAGE_SIZE = 25;

export function ApprovalQueue({ tenantId, onDecisionBusy }: {
  tenantId: string; onDecisionBusy: (busy: boolean) => void;
}) {
  const [approvals, setApprovals] = useState<ApprovalSummary[]>([]);
  const [review, setReview] = useState<ApprovalReview | null>(null);
  const [offset, setOffset] = useState(0);
  const [reason, setReason] = useState("");
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [revision, setRevision] = useState(0);

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError("");
    aegisApi.listApprovals(tenantId, offset, PAGE_SIZE).then((result) => {
      if (active) setApprovals(result);
    }).catch((err) => {
      if (active) {
        setApprovals([]);
        setError(err instanceof Error ? err.message : String(err));
      }
    }).finally(() => { if (active) setLoading(false); });
    return () => { active = false; };
  }, [tenantId, offset, revision]);

  async function loadReview(approvalId: string) {
    setBusy(true);
    setReview(null);
    setReason("");
    setError("");
    setNotice("");
    try {
      setReview(await aegisApi.getApproval(tenantId, approvalId));
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  }

  async function decide(decision: "approve" | "deny") {
    if (!review || (decision === "deny" && !reason.trim())) return;
    setBusy(true);
    onDecisionBusy(true);
    setError("");
    setNotice("");
    try {
      await aegisApi.decideApproval(tenantId, review.approval.approval_id, decision, reason.trim());
      setReview(null);
      setReason("");
      setNotice(`Decision recorded: ${decision}. Execution requires a separate resume.`);
      setRevision((value) => value + 1);
    } catch (err) {
      setReview(null);
      setError(err instanceof Error ? err.message : String(err));
      setRevision((value) => value + 1);
    } finally {
      setBusy(false);
      onDecisionBusy(false);
    }
  }

  return (
    <section aria-label="approval queue">
      <h2>Pending approvals for {tenantId}</h2>
      {error && <p role="alert">{error}</p>}
      {notice && <p role="status">{notice}</p>}
      {loading ? <p role="status">Loading approvals…</p> : (
        approvals.length === 0 ? <p>No pending approvals on this page.</p> : (
          <ul>{approvals.map((approval) => (
            <li key={approval.approval_id}>
              Run {approval.run_id}, {approval.tool_name}
              <button type="button" disabled={busy} onClick={() => loadReview(approval.approval_id)}>Review</button>
            </li>
          ))}</ul>
        )
      )}
      <button type="button" disabled={busy || loading || offset === 0} onClick={() => {
        setReview(null); setOffset(Math.max(0, offset - PAGE_SIZE));
      }}>Previous</button>
      <button type="button" disabled={busy || loading || approvals.length < PAGE_SIZE} onClick={() => {
        setReview(null); setOffset(offset + PAGE_SIZE);
      }}>Next</button>
      <button type="button" disabled={busy || loading} onClick={() => {
        setReview(null); setRevision((value) => value + 1);
      }}>Refresh</button>
      {review && (
        <div>
          <h3>Review step {review.step.step_id}</h3>
          <p>Run {review.approval.run_id}; tool {review.step.tool_name}</p>
          <pre>{JSON.stringify({ input: review.step.input, acceptance: review.step.acceptance_criteria }, null, 2)}</pre>
          <p>Plan: {review.approval.plan_hash}; policy: {review.approval.policy_version}</p>
          <p>Capability: {review.approval.capability_version}; expires: {review.approval.expires_at ?? "not specified"}</p>
          {review.knowledge && (
            <div>
              <p>Linked answer {review.knowledge.request_id}; SHA-256 {review.knowledge.response_sha256}</p>
              <ul>{review.knowledge.citations.map((citation) => (
                <li key={`${citation.document_id}:${citation.chunk_index}`}>
                  {citation.document_id}, chunk {citation.chunk_index}
                </li>
              ))}</ul>
              <p>Verify the answer and sources independently; their linkage does not prove correctness.</p>
            </div>
          )}
          <label>Decision reason:
            <input value={reason} onChange={(event) => setReason(event.target.value)} disabled={busy} />
          </label>
          <button type="button" disabled={busy} onClick={() => decide("approve")}>Approve</button>
          <button type="button" disabled={busy || !reason.trim()} onClick={() => decide("deny")}>Deny</button>
        </div>
      )}
    </section>
  );
}
