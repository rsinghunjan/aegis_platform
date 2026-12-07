// @vitest-environment jsdom
import { act } from "react";
import { createRoot } from "react-dom/client";
import { afterEach, expect, it, vi } from "vitest";
import { ApprovalQueue } from "./ApprovalQueue";
import { AnalyticsPanel } from "./AnalyticsPanel";

afterEach(() => {
  vi.unstubAllGlobals();
  document.body.innerHTML = "";
});

it("requires a review before sending a tenant-scoped approval", async () => {
  const approval = {
    approval_id: "approval-1", run_id: "run-1", step_id: "step-1",
    tenant_id: "tenant-a", tool_name: "restart", status: "pending",
    requested_at: null, expires_at: null, plan_hash: "plan",
    policy_version: "policy", capability_version: "capability",
  };
  const review = {
    approval, step: {
      step_id: "step-1", tool_name: "restart", input: { service: "api" },
      acceptance_criteria: {},
    }, knowledge: null,
  };
  const fetchMock = vi.fn(async (url: string, init?: RequestInit) => ({
    ok: true,
    json: async () => init?.method === "POST" ? {} : (
      url.includes("/approval-1?") ? review : [approval]
    ),
  }));
  vi.stubGlobal("fetch", fetchMock);
  Object.defineProperty(globalThis, "IS_REACT_ACT_ENVIRONMENT", { value: true, configurable: true });
  const container = document.createElement("div");
  document.body.append(container);
  const root = createRoot(container);
  await act(async () => { root.render(<ApprovalQueue tenantId="tenant-a" onDecisionBusy={() => {}} />); });
  expect(container.textContent).toContain("restart");
  expect(container.textContent).not.toContain("Approve");
  const reviewButton = Array.from(container.querySelectorAll("button")).find((button) => button.textContent === "Review");
  await act(async () => { reviewButton?.click(); });
  expect(container.textContent).toContain('"service": "api"');
  const approveButton = Array.from(container.querySelectorAll("button")).find((button) => button.textContent === "Approve");
  await act(async () => { approveButton?.click(); });
  expect(fetchMock).toHaveBeenCalledWith(
    "/agent/approvals/approval-1/decision",
    expect.objectContaining({
      method: "POST",
      body: JSON.stringify({ tenant_id: "tenant-a", decision: "approve", reason: "" }),
    }),
  );
  await act(async () => { root.unmount(); });
});

it("does not display an old tenant's approvals after switching tenants", async () => {
  let resolveFirst!: (result: unknown) => void;
  const first = new Promise((resolve) => { resolveFirst = resolve; });
  vi.stubGlobal("fetch", vi.fn((url: string) => {
    if (url.includes("tenant-a")) return first;
    return Promise.resolve({ ok: true, json: async () => [] });
  }));
  Object.defineProperty(globalThis, "IS_REACT_ACT_ENVIRONMENT", { value: true, configurable: true });
  const container = document.createElement("div");
  document.body.append(container);
  const root = createRoot(container);
  await act(async () => { root.render(<ApprovalQueue key="a" tenantId="tenant-a" onDecisionBusy={() => {}} />); });
  await act(async () => { root.render(<ApprovalQueue key="b" tenantId="tenant-b" onDecisionBusy={() => {}} />); });
  await act(async () => {
    resolveFirst({ ok: true, json: async () => [{ approval_id: "old", run_id: "old", tool_name: "secret-tool" }] });
    await first;
  });
  expect(container.textContent).toContain("tenant-b");
  expect(container.textContent).not.toContain("secret-tool");
  await act(async () => { root.unmount(); });
});

it("shows insight authorization failures rather than empty metrics", async () => {
  vi.stubGlobal("fetch", vi.fn().mockResolvedValue({
    ok: false, status: 403, text: async () => "denied",
  }));
  Object.defineProperty(globalThis, "IS_REACT_ACT_ENVIRONMENT", { value: true, configurable: true });
  const container = document.createElement("div");
  document.body.append(container);
  const root = createRoot(container);
  await act(async () => { root.render(<AnalyticsPanel tenantId="tenant-a" />); });
  expect(container.querySelector('[role="alert"]')?.textContent).toContain("403");
  await act(async () => { root.unmount(); });
});
