// @vitest-environment jsdom
import { act } from "react";
import { createRoot } from "react-dom/client";
import { afterEach, expect, it, vi } from "vitest";
import { IncidentAssistant } from "./IncidentAssistant";

afterEach(() => {
  vi.unstubAllGlobals();
  document.body.innerHTML = "";
});

it("submits a tenant-scoped investigation and shows sources and limitations", async () => {
  const fetchMock = vi.fn().mockResolvedValue({
    ok: true,
    json: async () => ({
      request_id: "request-1",
      status: "review_required",
      investigation: "Possible cause: connection pool exhaustion. [1]",
      citations: [{ document_id: "runbook-1", chunk_index: 2, score: 0.8 }],
      evaluation: {
        sources_retrieved: 1,
        cited_source_numbers: ["1"],
        invalid_source_numbers: ["3"],
        lexical_grounding: { score: 0.5, grounded: false, unsupported: [], abstained: false },
      },
    }),
  });
  vi.stubGlobal("fetch", fetchMock);
  Object.defineProperty(globalThis, "IS_REACT_ACT_ENVIRONMENT", { value: true, configurable: true });
  const container = document.createElement("div");
  document.body.append(container);
  const root = createRoot(container);
  await act(async () => { root.render(<IncidentAssistant tenantId="tenant-a" />); });
  const textarea = container.querySelector("textarea")!;
  await act(async () => {
    Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, "value")!.set!.call(textarea, "Database failures");
    textarea.dispatchEvent(new Event("input", { bubbles: true }));
  });
  await act(async () => { container.querySelector("form")!.requestSubmit(); });
  expect(fetchMock).toHaveBeenCalledWith(
    "/operator/ai/incidents/investigate",
    expect.objectContaining({
      method: "POST",
      body: JSON.stringify({ tenant_id: "tenant-a", incident: "Database failures" }),
    }),
  );
  expect(container.textContent).toContain("Possible cause: connection pool exhaustion");
  expect(container.textContent).toContain("Document runbook-1, chunk 2");
  expect(container.textContent).toContain("Out-of-range references: 3");
  expect(container.textContent).toContain("Lexical grounding: not passed");
  expect(container.textContent).toContain("does not verify factual or remediation correctness");
  await act(async () => { root.unmount(); });
});

it("shows missing evidence rather than a recommendation", async () => {
  vi.stubGlobal("fetch", vi.fn().mockResolvedValue({
    ok: true,
    json: async () => ({
      request_id: "request-2", status: "insufficient_evidence", investigation: null,
      citations: [], evaluation: {
        sources_retrieved: 0, cited_source_numbers: [], invalid_source_numbers: [],
        lexical_grounding: null,
      },
    }),
  }));
  Object.defineProperty(globalThis, "IS_REACT_ACT_ENVIRONMENT", { value: true, configurable: true });
  const container = document.createElement("div");
  document.body.append(container);
  const root = createRoot(container);
  await act(async () => { root.render(<IncidentAssistant tenantId="tenant-b" />); });
  const textarea = container.querySelector("textarea")!;
  await act(async () => {
    Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, "value")!.set!.call(textarea, "Unknown incident");
    textarea.dispatchEvent(new Event("input", { bubbles: true }));
  });
  await act(async () => { container.querySelector("form")!.requestSubmit(); });
  expect(container.textContent).toContain("No sources were retrieved");
  expect(container.textContent).not.toContain("Investigation for human review");
  expect(container.textContent).not.toContain("Create governed action");
  await act(async () => { root.unmount(); });
});

it("links an investigation to an action and requires separate review and resume", async () => {
  let state = "PENDING";
  let planned = false;
  const requests: string[] = [];
  vi.stubGlobal("fetch", vi.fn(async (path: string, init?: RequestInit) => {
    requests.push(`${init?.method ?? "GET"} ${path}`);
    if (path === "/operator/ai/incidents/investigate") {
      return { ok: true, json: async () => ({
        request_id: "incident-1", status: "review_required",
        investigation: "Inspect the pool and consider a restart. [1]",
        citations: [{ document_id: "runbook", chunk_index: 0, score: 0.9 }],
        evaluation: {
          sources_retrieved: 1, cited_source_numbers: ["1"],
          invalid_source_numbers: [], lexical_grounding: null,
        },
      }) };
    }
    if (path === "/ai/actions") {
      expect(JSON.parse(init!.body as string)).toEqual({
        tenant_id: "tenant-a", answer_request_id: "incident-1",
        goal: "Review pool restart", budget: 0,
      });
      return { ok: true, json: async () => ({ run_id: "run-1", status: "PENDING" }) };
    }
    if (path === "/agent/runs/run-1/execute") {
      planned = true;
      state = "WAITING_APPROVAL";
      return { ok: true, json: async () => ({ status: "QUEUED" }) };
    }
    if (path === "/agent/approvals/approval-1/decision") {
      expect(JSON.parse(init!.body as string).decision).toBe("approve");
      state = "PENDING";
      return { ok: true, json: async () => ({ status: "APPROVED" }) };
    }
    if (path === "/agent/runs/run-1/resume") {
      state = "SUCCEEDED";
      return { ok: true, json: async () => ({ status: "QUEUED" }) };
    }
    if (path === "/ai/actions/run-1?tenant_id=tenant-a") {
      return { ok: true, json: async () => ({
        run: { run_id: "run-1", status: state },
        plan: planned ? { steps: [{
          step_id: "step-1", tool_name: "restart_pool",
          input: { service: "db" }, acceptance_criteria: {},
        }] } : null,
        knowledge: {
          request_id: "incident-1", response_sha256: "hash",
          citations: [{ document_id: "runbook", chunk_index: 0, score: 0.9 }],
        },
        approvals: state === "WAITING_APPROVAL"
          ? [{ approval_id: "approval-1", step_id: "step-1", tool_name: "restart_pool" }]
          : [],
      }) };
    }
    throw new Error(`unexpected request ${path}`);
  }));
  Object.defineProperty(globalThis, "IS_REACT_ACT_ENVIRONMENT", { value: true, configurable: true });
  const container = document.createElement("div");
  document.body.append(container);
  const root = createRoot(container);
  await act(async () => { root.render(<IncidentAssistant tenantId="tenant-a" />); });
  const setText = (element: HTMLTextAreaElement, value: string) => {
    Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, "value")!.set!.call(element, value);
    element.dispatchEvent(new Event("input", { bubbles: true }));
  };
  const button = (text: string) =>
    Array.from(container.querySelectorAll("button")).find((item) => item.textContent === text)!;
  await act(async () => { setText(container.querySelector("textarea")!, "Database failures"); });
  await act(async () => { container.querySelector("form")!.requestSubmit(); });
  await act(async () => { setText(container.querySelectorAll("textarea")[1], "Review pool restart"); });
  await act(async () => { container.querySelectorAll("form")[1].requestSubmit(); });
  expect(container.textContent).toContain("No tool has been executed");
  expect(requests.some((request) => request.includes("/execute"))).toBe(false);
  await act(async () => { button("Queue planning").click(); });
  expect(container.textContent).toContain("restart_pool");
  expect(container.textContent).toContain('"service": "db"');
  expect(requests.some((request) => request.includes("/resume"))).toBe(false);
  await act(async () => { button("Approve").click(); });
  expect(requests.some((request) => request.includes("/resume"))).toBe(false);
  await act(async () => { button("Queue resume").click(); });
  expect(container.textContent).toContain("Status: SUCCEEDED");
  await act(async () => { root.unmount(); });
});

it("keeps the created run ID when loading its details fails", async () => {
  const fetchMock = vi.fn(async (path: string) => {
    if (path === "/operator/ai/incidents/investigate") {
      return { ok: true, json: async () => ({
        request_id: "incident-1", status: "review_required", investigation: "Review. [1]",
        citations: [{ document_id: "runbook", chunk_index: 0, score: 0.9 }],
        evaluation: {
          sources_retrieved: 1, cited_source_numbers: ["1"],
          invalid_source_numbers: [], lexical_grounding: null,
        },
      }) };
    }
    if (path === "/ai/actions") {
      return { ok: true, json: async () => ({ run_id: "run-1", status: "PENDING" }) };
    }
    return { ok: false, status: 503, text: async () => "unavailable" };
  });
  vi.stubGlobal("fetch", fetchMock);
  Object.defineProperty(globalThis, "IS_REACT_ACT_ENVIRONMENT", { value: true, configurable: true });
  const container = document.createElement("div");
  document.body.append(container);
  const root = createRoot(container);
  await act(async () => { root.render(<IncidentAssistant tenantId="tenant-a" />); });
  const setText = (element: HTMLTextAreaElement, value: string) => {
    Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, "value")!.set!.call(element, value);
    element.dispatchEvent(new Event("input", { bubbles: true }));
  };
  await act(async () => { setText(container.querySelector("textarea")!, "Database failures"); });
  await act(async () => { container.querySelector("form")!.requestSubmit(); });
  await act(async () => { setText(container.querySelectorAll("textarea")[1], "Review restart"); });
  await act(async () => { container.querySelectorAll("form")[1].requestSubmit(); });
  expect(container.textContent).toContain("unavailable");
  expect(Array.from(container.querySelectorAll("input")).some((input) => input.value === "run-1")).toBe(true);
  const create = Array.from(container.querySelectorAll("button")).find(
    (item) => item.textContent === "Create governed action",
  )!;
  expect(create.disabled).toBe(true);
  expect(fetchMock.mock.calls.filter(([path]) => path === "/ai/actions")).toHaveLength(1);
  await act(async () => { root.unmount(); });
});

it("does not display an old tenant's pending investigation after a tenant switch", async () => {
  let resolveFirst!: (result: unknown) => void;
  const first = new Promise((resolve) => { resolveFirst = resolve; });
  vi.stubGlobal("fetch", vi.fn().mockReturnValue(first));
  Object.defineProperty(globalThis, "IS_REACT_ACT_ENVIRONMENT", { value: true, configurable: true });
  const container = document.createElement("div");
  document.body.append(container);
  const root = createRoot(container);
  await act(async () => { root.render(<IncidentAssistant key="a" tenantId="tenant-a" />); });
  const textarea = container.querySelector("textarea")!;
  await act(async () => {
    Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, "value")!.set!.call(textarea, "Database failures");
    textarea.dispatchEvent(new Event("input", { bubbles: true }));
  });
  await act(async () => { container.querySelector("form")!.requestSubmit(); });
  await act(async () => { root.render(<IncidentAssistant key="b" tenantId="tenant-b" />); });
  await act(async () => {
    resolveFirst({
      ok: true, json: async () => ({
        request_id: "a-request", status: "review_required", investigation: "tenant-a private result",
        citations: [], evaluation: {
          sources_retrieved: 0, cited_source_numbers: [], invalid_source_numbers: [], lexical_grounding: null,
        },
      }),
    });
    await first;
  });
  expect(container.textContent).not.toContain("tenant-a private result");
  await act(async () => { root.unmount(); });
});
