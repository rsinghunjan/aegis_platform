import { useEffect, useState } from "react";
import { aegisApi, AIInsights } from "../api/client";

export function AnalyticsPanel({ tenantId }: { tenantId: string }) {
  const [insights, setInsights] = useState<AIInsights | null>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    let active = true;
    aegisApi.getInsights(tenantId).then((result) => {
      if (active) setInsights(result);
    }).catch((err) => {
      if (active) setError(err instanceof Error ? err.message : String(err));
    });
    return () => { active = false; };
  }, [tenantId]);

  if (error) return <p role="alert">Failed to load insights: {error}</p>;
  if (!insights) return <p role="status">Loading insights…</p>;

  const summary = insights.summary;
  return (
    <section aria-label="AI insights">
      <h2>AI insights for {summary.tenant_id}</h2>
      <p>These are bounded telemetry estimates; data may fall back to process-local state during a database outage.</p>
      <dl>
        <dt>Answers</dt><dd>{summary.answers}</dd>
        <dt>Answer failure rate</dt><dd>{(summary.failure_rate * 100).toFixed(1)}%</dd>
        <dt>Uncited answer rate</dt><dd>{(summary.uncited_rate * 100).toFixed(1)}%</dd>
        <dt>Answer p95 latency</dt><dd>{summary.p95_latency_ms.toFixed(1)} ms</dd>
        <dt>Estimated answer cost</dt><dd>${summary.total_cost_usd.toFixed(4)}</dd>
        <dt>Inference calls / failures</dt><dd>{summary.inferences} / {summary.inference_failures}</dd>
        <dt>Estimated inference cost</dt><dd>${summary.inference_cost_usd.toFixed(4)}</dd>
        <dt>Quota rejections</dt><dd>{summary.quota_rejections}</dd>
        <dt>Agent events / failures</dt><dd>{summary.agent_events} / {summary.agent_failures}</dd>
      </dl>
      <h3>Recommendations</h3>
      {insights.recommendations.length === 0 ? <p>No recommendations.</p> : (
        <ul>{insights.recommendations.map((item) => <li key={item.code}>{item.action}</li>)}</ul>
      )}
      <h3>Advisory policy suggestions</h3>
      <p>Suggestions are not applied automatically and require separate review.</p>
      {insights.policy_suggestions.length === 0 ? <p>No suggestions.</p> : (
        <ul>{insights.policy_suggestions.map((item) => (
          <li key={`${item.policy}:${item.change}`}>{item.policy}: {item.change} — {item.reason}</li>
        ))}</ul>
      )}
    </section>
  );
}
