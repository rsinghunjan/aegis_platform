# Aegis AI Operations Dashboard

An operator dashboard for AI/ML/LLM workflows, using the APIs exposed by
`production.py`. It surfaces knowledge workflows, governance, evidence, and
operational status surrounding agent runs.

## Features
- **AI Run Monitor** — polls `/operator/agent/runs` and shows run status.
- **Governance Queue** — lists pending approvals for operator decisions.
- **AI Evidence Explorer** — renders a run's evidence hash chain and flags breaks.
- **Run Analytics** — aggregates run counts by status.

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

## Build

```bash
npm run build
```

Outputs a static bundle to `dist/`, which can be served by any static file
server or embedded behind the control plane's reverse proxy.
