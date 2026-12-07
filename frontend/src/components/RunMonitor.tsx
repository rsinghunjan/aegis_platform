import { useEffect, useState } from "react";
import { aegisApi, AgentRunSummary } from "../api/client";

/** Lists agent runs with their current status, polling for live updates. */
export function RunMonitor({ tenantId }: { tenantId: string }) {
  const [runs, setRuns] = useState<AgentRunSummary[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [offset, setOffset] = useState(0);

  useEffect(() => {
    let cancelled = false;

    async function load() {
      try {
        const data = await aegisApi.listRuns(tenantId, offset);
        if (!cancelled) {
          setRuns(data.items);
          setError(null);
        }
      } catch (err) {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : String(err));
        }
      }
    }

    load();
    const interval = setInterval(load, 5000);
    return () => {
      cancelled = true;
      clearInterval(interval);
    };
  }, [tenantId, offset]);

  if (error) {
    return <div role="alert">Failed to load runs: {error}</div>;
  }

  return (
    <section aria-label="agent run monitor">
      <h2>Agent Runs for {tenantId}</h2>
      <table>
        <thead>
          <tr>
            <th>ID</th>
            <th>Goal hash</th>
            <th>Status</th>
            <th>Risk</th>
            <th>Created</th>
          </tr>
        </thead>
        <tbody>
          {runs.map((run) => (
            <tr key={run.run_id}>
              <td>{run.run_id}</td>
              <td>{run.goal_hash}</td>
              <td>{run.status}</td>
              <td>{run.risk}</td>
              <td>{run.created_at}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <button disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - 50))}>Previous</button>
      <button disabled={runs.length < 50} onClick={() => setOffset(offset + 50)}>Next</button>
    </section>
  );
}
