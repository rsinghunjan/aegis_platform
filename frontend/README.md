# Aegis AI Operations Dashboard

An operator dashboard for AI/ML/LLM workflows, using the APIs exposed by
`production.py`. It surfaces knowledge workflows, governance, evidence, and
operational status surrounding agent runs.

## Features
- **AI Run Monitor** — polls `/operator/agent/runs` and shows run status.
- **Governance Queue** — lists tenant-scoped pending approvals and shows the
  planned step before an authorized decision.
- **AI Evidence Explorer** — displays evidence hash links; it does not
  cryptographically verify them.
- **AI Insights** — shows tenant-scoped telemetry, recommendations, and
  advisory policy suggestions.
- **Incident Assistant** — submits an incident report for tenant-scoped,
  advisory investigation and displays retrieved source references and checks.
  An optional separate read-only timeline displays configured live telemetry;
  that telemetry is not used by the investigation. The assistant does not
  validate recommendations or execute fixes.

## Development

```bash
cd frontend
npm install
npm run dev
```

The dev server proxies `/ai`, `/operator`, and `/agent` requests to
`http://localhost:8000` (the FastAPI control plane) — see `vite.config.ts`.
The knowledge workbench can create a follow-up action from a cited answer,
inspect its plan, decide pending step approvals, and queue resumption. It does
not implement a browser OIDC login or attach bearer tokens. Deploy it with an
appropriate authenticated integration or identity-aware proxy; entering a
tenant ID does not authenticate the user. Each caller still needs the
corresponding tenant-scoped API permissions.
Operations views use `operator_read` for insights and run monitoring, `read`
for evidence and approval review, and `approve` for decisions. Approving a
step does not automatically resume execution. Insight telemetry is bounded and
may fall back to process-local state if its database is unavailable.
The incident assistant requires `operator_read`, `ai_generate`, and
`ai_knowledge_read` to show source text; its reports and retrieved knowledge
are sent to the configured model provider. The optional timeline requires
`operator_read`, `incident_telemetry_read`, and an explicitly configured
tenant-scoped evidence collector; its log data can be sensitive.

## Build

```bash
npm run build
```

Outputs a static bundle to `dist/`, which can be served by any static file
server or embedded behind the control plane's reverse proxy.
