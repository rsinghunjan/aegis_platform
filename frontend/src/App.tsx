import { useState } from "react";
import { RunMonitor } from "./components/RunMonitor";
import { ApprovalQueue } from "./components/ApprovalQueue";
import { EvidenceExplorer } from "./components/EvidenceExplorer";
import { AnalyticsPanel } from "./components/AnalyticsPanel";
import { AIWorkbench } from "./components/AIWorkbench";
import { IncidentAssistant } from "./components/IncidentAssistant";

type Tab = "workflows" | "incidents" | "runs" | "approvals" | "evidence" | "analytics";

export default function App() {
  const [tab, setTab] = useState<Tab>("workflows");
  const [tenantId, setTenantId] = useState("");
  const [selectedRunId, setSelectedRunId] = useState("");
  const [decisionBusy, setDecisionBusy] = useState(false);

  return (
    <main>
      <h1>Aegis AI Operations</h1>
      <p>Production operations for governed AI, ML, and LLM workflows.</p>
      {tab !== "workflows" && (
        <label>
          Tenant ID:
          <input value={tenantId} disabled={decisionBusy} onChange={(event) => {
            setTenantId(event.target.value);
            setSelectedRunId("");
          }} />
        </label>
      )}
      <nav>
        <button onClick={() => setTab("runs")}>AI Runs</button>
        <button onClick={() => setTab("workflows")}>AI Workflows</button>
        <button onClick={() => setTab("incidents")}>Incident Assistant</button>
        <button onClick={() => setTab("approvals")}>Governance</button>
        <button onClick={() => setTab("evidence")}>AI Evidence</button>
        <button onClick={() => setTab("analytics")}>Run Analytics</button>
      </nav>

      {tab === "workflows" && <AIWorkbench />}
      {tab !== "workflows" && !tenantId.trim() && <p>Enter a tenant ID to load operations.</p>}
      {tab === "incidents" && tenantId.trim() && (
        <IncidentAssistant key={tenantId} tenantId={tenantId} />
      )}
      {tab === "runs" && tenantId.trim() && <RunMonitor key={tenantId} tenantId={tenantId} />}
      {tab === "approvals" && tenantId.trim() && (
        <ApprovalQueue key={tenantId} tenantId={tenantId} onDecisionBusy={setDecisionBusy} />
      )}
      {tab === "evidence" && (
        <div>
          <label>
            Run ID:
            <input
              value={selectedRunId}
              onChange={(e) => setSelectedRunId(e.target.value)}
            />
          </label>
          {tenantId.trim() && selectedRunId && (
            <EvidenceExplorer key={`${tenantId}:${selectedRunId}`} tenantId={tenantId} runId={selectedRunId} />
          )}
        </div>
      )}
      {tab === "analytics" && tenantId.trim() && <AnalyticsPanel key={tenantId} tenantId={tenantId} />}
    </main>
  );
}
