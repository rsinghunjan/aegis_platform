import { afterEach, expect, it, vi } from "vitest";
import { aegisApi } from "./client";

afterEach(() => vi.unstubAllGlobals());

it("uses the tenant-scoped knowledge action and approval APIs", async () => {
  const fetchMock = vi.fn().mockResolvedValue({
    ok: true,
    json: async () => ({}),
  });
  vi.stubGlobal("fetch", fetchMock);

  await aegisApi.createKnowledgeAction("tenant/a", "answer-1", "review", 2);
  expect(fetchMock).toHaveBeenLastCalledWith("/ai/actions", expect.objectContaining({
    method: "POST",
    body: JSON.stringify({
      tenant_id: "tenant/a", answer_request_id: "answer-1", goal: "review", budget: 2,
    }),
  }));
  await aegisApi.getKnowledgeAction("tenant/a", "run/1");
  expect(fetchMock).toHaveBeenLastCalledWith(
    "/ai/actions/run%2F1?tenant_id=tenant%2Fa", expect.any(Object),
  );
  await aegisApi.decideKnowledgeAction("tenant/a", "approval-1", "deny", "unsafe");
  expect(fetchMock).toHaveBeenLastCalledWith(
    "/agent/approvals/approval-1/decision",
    expect.objectContaining({
      method: "POST",
      body: JSON.stringify({ tenant_id: "tenant/a", decision: "deny", reason: "unsafe" }),
    }),
  );
  await aegisApi.dispatchKnowledgeAction("tenant/a", "run-1", true);
  expect(fetchMock).toHaveBeenLastCalledWith(
    "/agent/runs/run-1/resume",
    expect.objectContaining({ body: JSON.stringify({ tenant_id: "tenant/a" }) }),
  );
});

it("surfaces API authorization failures", async () => {
  vi.stubGlobal("fetch", vi.fn().mockResolvedValue({
    ok: false, status: 403, text: async () => "denied",
  }));
  await expect(aegisApi.getKnowledgeAction("a", "run")).rejects.toThrow("403");
});
