export interface AgentRunSummary {
  run_id: string;
  goal_hash: string;
  status: string;
  risk: string;
  created_at: string;
  updated_at: string;
  result_hash: string | null;
}

export interface ApprovalSummary {
  approval_id: string;
  run_id: string;
  step_id: string;
  tenant_id: string;
  tool_name: string;
  status: string;
  requested_at: string | null;
  expires_at: string | null;
  plan_hash: string | null;
  policy_version: string | null;
  capability_version: string | null;
}

export interface ApprovalReview {
  approval: ApprovalSummary;
  step: {
    step_id: string;
    tool_name: string;
    input: Record<string, unknown>;
    acceptance_criteria: Record<string, unknown>;
  };
  knowledge: KnowledgeAction["knowledge"] | null;
}

export interface AIInsights {
  summary: {
    tenant_id: string;
    answers: number;
    failure_rate: number;
    uncited_rate: number;
    p95_latency_ms: number;
    total_cost_usd: number;
    quota_rejections: number;
    inferences: number;
    inference_failures: number;
    inference_cost_usd: number;
    agent_events: number;
    agent_failures: number;
  };
  recommendations: Array<{ code: string; action: string }>;
  policy_suggestions: Array<{
    policy: string; change: string; reason: string; requires_human_approval: boolean;
  }>;
}

export interface EvidenceEntry {
  evidence_id: string;
  run_id: string;
  kind: string;
  sha256: string;
  previous_sha256: string | null;
  metadata: Record<string, unknown>;
  created_at: string;
}

export interface AIAnswer {
  request_id: string;
  answer: string;
  model: string;
  provider: string;
  input_tokens: number;
  output_tokens: number;
  latency_ms: number;
  citations: Array<{
    document_id: string;
    chunk_index: number;
    score: number;
  }>;
}

export interface IncidentInvestigation {
  request_id: string;
  status: "review_required" | "insufficient_evidence";
  investigation: string | null;
  citations: AIAnswer["citations"];
  source_texts: string[];
  evaluation: {
    sources_retrieved: number;
    cited_source_numbers: string[];
    invalid_source_numbers: string[];
    lexical_grounding: {
      score: number;
      grounded: boolean;
      abstained: boolean;
      unsupported: string[];
    } | null;
  };
}

export interface IncidentEvidenceTimeline {
  collected_at: string;
  namespace: string;
  truncated: boolean;
  events: Array<{
    kind: "alert" | "metric" | "log" | "deployment";
    observed_at: string;
    summary: string;
  }>;
}

export interface KnowledgeAction {
  run: { run_id: string; status: string };
  plan: {
    steps: Array<{
      step_id: string;
      tool_name: string;
      input: Record<string, unknown>;
      acceptance_criteria: Record<string, unknown>;
    }>;
  } | null;
  knowledge: {
    request_id: string;
    response_sha256: string;
    citations: AIAnswer["citations"];
  };
  approvals: Array<{ approval_id: string; step_id: string; tool_name: string }>;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...init,
  });
  if (!response.ok) {
    const body = await response.text();
    throw new Error(`request to ${path} failed (${response.status}): ${body}`);
  }
  return (await response.json()) as T;
}

export const aegisApi = {
  ingestKnowledge: (tenantId: string, document: string) =>
    request<{ document_id: string; chunks_indexed: number; embedding_provider: string }>(
      "/ai/knowledge",
      { method: "POST", body: JSON.stringify({ tenant_id: tenantId, document }) },
    ),
  answerAI: (tenantId: string, query: string) =>
    request<AIAnswer>("/ai/answer", {
      method: "POST",
      body: JSON.stringify({ tenant_id: tenantId, query }),
    }),
  investigateIncident: (tenantId: string, incident: string) =>
    request<IncidentInvestigation>("/operator/ai/incidents/investigate", {
      method: "POST",
      body: JSON.stringify({ tenant_id: tenantId, incident, include_source_text: true }),
    }),
  getIncidentEvidence: (tenantId: string) =>
    request<IncidentEvidenceTimeline>(
      `/operator/ai/incidents/evidence?tenant_id=${encodeURIComponent(tenantId)}`,
    ),
  createKnowledgeAction: (tenantId: string, requestId: string, goal: string, budget: number) =>
    request<{ run_id: string; status: string }>("/ai/actions", {
      method: "POST",
      body: JSON.stringify({
        tenant_id: tenantId, answer_request_id: requestId, goal, budget,
      }),
    }),
  getKnowledgeAction: (tenantId: string, runId: string) =>
    request<KnowledgeAction>(
      `/ai/actions/${encodeURIComponent(runId)}?tenant_id=${encodeURIComponent(tenantId)}`,
    ),
  dispatchKnowledgeAction: (tenantId: string, runId: string, resume: boolean) =>
    request<{ status: string }>(
      `/agent/runs/${encodeURIComponent(runId)}/${resume ? "resume" : "execute"}`,
      { method: "POST", body: JSON.stringify({ tenant_id: tenantId }) },
    ),
  decideKnowledgeAction: (
    tenantId: string, approvalId: string, decision: "approve" | "deny", reason: string,
  ) =>
    request<{ status: string }>(
      `/agent/approvals/${encodeURIComponent(approvalId)}/decision`,
      { method: "POST", body: JSON.stringify({ tenant_id: tenantId, decision, reason }) },
    ),
  getInsights: (tenantId: string) =>
    request<AIInsights>(`/operator/ai/insights?tenant_id=${encodeURIComponent(tenantId)}`),
  listRuns: (tenantId: string, offset = 0, limit = 50) =>
    request<{ items: AgentRunSummary[]; offset: number; limit: number }>(
      `/operator/agent/runs?tenant_id=${encodeURIComponent(tenantId)}&offset=${offset}&limit=${limit}`,
    ),
  listApprovals: (tenantId: string, offset = 0, limit = 50) =>
    request<ApprovalSummary[]>(
      `/agent/approvals?tenant_id=${encodeURIComponent(tenantId)}&status=pending&offset=${offset}&limit=${limit}`,
    ),
  getApproval: (tenantId: string, approvalId: string) =>
    request<ApprovalReview>(
      `/agent/approvals/${encodeURIComponent(approvalId)}?tenant_id=${encodeURIComponent(tenantId)}`,
    ),
  decideApproval: (tenantId: string, approvalId: string, decision: "approve" | "deny", reason: string) =>
    request<{ approval: ApprovalSummary; status: string; run_id: string }>(`/agent/approvals/${encodeURIComponent(approvalId)}/decision`, {
      method: "POST",
      body: JSON.stringify({ tenant_id: tenantId, decision, reason }),
    }),
  listEvidence: (tenantId: string, runId: string) =>
    request<EvidenceEntry[]>(
      `/agent/runs/${encodeURIComponent(runId)}/evidence?tenant_id=${encodeURIComponent(tenantId)}`,
    ),
};
