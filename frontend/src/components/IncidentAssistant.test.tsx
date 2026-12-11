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
      source_texts: ["Inspect the connection pool."],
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
      body: JSON.stringify({
        tenant_id: "tenant-a", incident: "Database failures", include_source_text: true,
      }),
    }),
  );
  expect(container.textContent).toContain("Possible cause: connection pool exhaustion");
  expect(container.textContent).toContain("Document runbook-1, chunk 2");
  expect(container.textContent).toContain("Inspect the connection pool.");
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
  await act(async () => { root.unmount(); });
});

it("loads a separate read-only timeline and labels truncated results", async () => {
  const fetchMock = vi.fn().mockResolvedValue({
    ok: true,
    json: async () => ({
      namespace: "team-a",
      collected_at: "2025-01-01T00:05:00+00:00",
      truncated: true,
      events: [{ kind: "log", observed_at: "2025-01-01T00:00:02+00:00", summary: "database unavailable" }],
    }),
  });
  vi.stubGlobal("fetch", fetchMock);
  Object.defineProperty(globalThis, "IS_REACT_ACT_ENVIRONMENT", { value: true, configurable: true });
  const container = document.createElement("div");
  document.body.append(container);
  const root = createRoot(container);
  await act(async () => { root.render(<IncidentAssistant tenantId="tenant-a" />); });
  const button = Array.from(container.querySelectorAll("button")).find(
    (item) => item.textContent === "Load evidence timeline",
  )!;
  await act(async () => { button.click(); });
  expect(fetchMock).toHaveBeenCalledWith(
    "/operator/ai/incidents/evidence?tenant_id=tenant-a", expect.any(Object),
  );
  expect(container.textContent).toContain("database unavailable");
  expect(container.textContent).toContain("Results may be truncated");
  expect(container.textContent).toContain("not sent to the model");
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
