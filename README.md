# Aegis: Production Platform for AI Systems

Aegis is an AI-first production platform for building, deploying, and operating
AI/ML/LLM systems. Its supported workflow connects tenant-authorized knowledge
ingestion and retrieval-augmented inference with durable, policy-governed agent
runs, operator review, and evidence. Model lifecycle, multimodal, evaluation,
security, observability, and deployment components support this workflow.

The repository includes focused components for model training and registry
workflows, inference providers, embeddings and RAG, multimodal systems, and
agent orchestration. Production controls—including tenant isolation, policy and
approval gates, evidence and audit trails, monitoring, and deployment
automation—are designed to support those AI workflows. The canonical lightweight
control-plane entry point is `production:app`; optional cloud, GPU/TPU, model,
and legacy API integrations are not required to start it.

## AI production capabilities

- **Model lifecycle:** training examples and pipelines, model registry,
  artifact verification, and promotion workflows.
- **Inference and serving:** provider abstractions and inference routing, with
  optional hosted, local, and accelerator-backed integrations.
- **RAG and knowledge workflows:** the canonical app exposes tenant-authorized
  document ingestion and retrieval-augmented inference through `/ai/knowledge`
  and `/ai/answer`. Knowledge is stored in SQL, with PostgreSQL/pgvector
  support; local hash embeddings are a development-only reference.
- **Agents and multimodal AI:** durable, tool-based agent runs and modular
  multimodal workflows for capabilities such as vision and speech.
- **Evaluation and operations:** evaluation and drift-monitoring utilities,
  operational analytics, and evidence-backed rollout controls.
- **Responsible production operations:** identity, tenant-scoped authorization,
  safety and policy enforcement, human approvals, auditability, and deployment
  controls apply around AI workloads.

The product is organized around a practical lifecycle: index tenant knowledge
and query it with an AI provider; create durable agent runs using registered
capabilities; review approvals and evidence; and operate workloads using the
existing monitoring, promotion, and deployment integrations. The local
SQLite knowledge store is a development/reference implementation; use
PostgreSQL for shared multi-worker storage. See
[`docs/ai_workflows.md`](docs/ai_workflows.md) for setup, API examples, and
production boundaries.

## Local quickstart

```bash
python -m pip install -r requirements-control-plane.txt
export AEGIS_ALLOW_DEV_PROVIDERS=true
uvicorn production:app --host 127.0.0.1 --port 8000
```

The flag permits the development echo provider and local hash embeddings; do not
use it in production. Without it, configure a real model provider and embeddings.
For the OpenAI-compatible inference and embedding adapter, install the
`ai` extra with `python -m pip install -e '.[ai]'`.

The default agent database is `sqlite:///./aegis_agent.db`. Configure
`AEGIS_AGENT_DATABASE_URL` to override it. `DATABASE_URL` is used as a
compatibility fallback. The application provides `/healthz`, `/readyz`, `/ai/knowledge`, `/ai/answer`,
`/agent/runs`, and tenant-scoped run/evidence/approval endpoints. A safe tool
must be registered by the embedding application before an agent plan can call
it; planner output cannot execute shell or Python code.

`GET /operator/governance/status` reports the live governance posture for a
tenant (identity/authorizer wiring, policy autonomy mode and version, evidence
anchoring, and execution dispatcher configuration) for compliance dashboards
and operator review. See [`docs/GOVERNANCE.md`](docs/GOVERNANCE.md) for the
full governance control map.

Agent HTTP routes fail closed until configured with an OIDC action-scope
authorizer, OPA, or a
`tenant_authorizer(request, tenant_id, action, actor)` callback. The service
must derive identity and tenant membership from trusted auth context;
request-body tenant and actor fields are not credentials. The default app has
no authorizer or dispatcher unless configured, so protected requests fail
closed. Production startup requires action-aware authorization, a principal
resolver, a dispatcher, PostgreSQL stores, and disabled development providers.
See the [deployment guide](docs/production-agent-platform.md) for authorization
configuration and remaining release gates.

`POST /agent/runs` only creates a durable run. Execution is queued separately
through `/agent/runs/{run_id}/execute` using the injected
`execution_dispatcher`; worker processes use `AgentWorker` and register their
own trusted tool handlers. Dispatch messages carry identity-resolver output,
not body-supplied role or scope values. Approval routes record decisions using
the principal returned by `principal_resolver`; the request body's `actor` field
is ignored.

Run tests with:

```bash
python -m pytest
```

Build and run the container with:

```bash
docker build -t aegis-platform .
docker run --rm -p 8000:8000 -v aegis-data:/data \
  -e AEGIS_ALLOW_DEV_PROVIDERS=true \
  -e AEGIS_AI_DATABASE_URL=sqlite:////data/aegis_ai.db aegis-platform
```

For an API and agent worker using external production services, see the
[production deployment guide](docs/production-agent-platform.md). The single
container above is a reference setup, not a production deployment.

## Canonical runtime and safety

- `production.py` is the FastAPI application entry point.
- `orchestrator.py` is the reusable agent orchestration facade.
- `agentic/runtime.py` owns typed run/plan/tool/policy/approval/evidence models,
  SQLite/PostgreSQL persistence, idempotency, execution, verification, and
  audit hashes.
- `api/memory.py` retains the compatible in-process `ConversationMemory` and
  adds an optional tenant/session-scoped persistent backend with retention and
  bounded compaction; the control plane does not mount it automatically.
- `agentic/worker.py` is the separate agent execution boundary. `api/tasks.py`
  is a distinct Celery lifecycle adapter for registered jobs; it executes only
  explicitly registered handlers and retries only handlers declared idempotent.

Risk levels `low`, `medium`, and `high` are declared on tool metadata. Explicit
autonomy modes are `disabled`, `advisory`, `supervised`, and
`autonomous-for-low-risk` (the default). Advisory and supervised modes require
explicit approval before any execution; autonomous-for-low-risk still requires
approval for medium/high-risk tools. `AEGIS_AUTONOMY_ENABLED=false` is a global
kill switch. Approval expiration fails closed. The OpenAI-compatible planner validates plans
and falls back to deterministic JSON planning.
The catalog is hash-versioned; signatures require an injected signer. Tool
handlers are trusted adapters. Low-risk tools run in-process with bounded
payloads and timeouts, not OS-level isolation. High-risk tools require the
configured gVisor executor; medium-risk tools may opt in. The sandbox tests use
a mocked container client and do not establish live isolation.
Approvals bind to the plan hash, policy version, capability version, and
tenant/run/step/tool. Optional `aegis_policy` engines are composed deny-on-
disagreement; unknown or unsatisfied obligations fail closed. Evidence hashes
are linked into a verifiable per-run chain, but the chain head should be
externally anchored to protect against deletion or wholesale database
replacement. See
[`docs/agentic_runtime.md`](docs/agentic_runtime.md) for the state machine and
configuration details. The consolidated environment and integration settings
reference is in that guide. See [`docs/GOVERNANCE.md`](docs/GOVERNANCE.md) for
a control-by-control map of identity, policy/approval, evidence, risk-tiered
execution, and operator/compliance reporting.

## Implemented versus optional

**Implemented here:** health/readiness, tenant-authorized knowledge ingestion and
retrieval-augmented inference with durable tenant-scoped SQL storage, configurable
provider routing, per-request cost estimates and hash-only inference audit,
registered tool execution, deterministic and optional LLM planning, policy and
approval gates, hash-versioned capabilities, bounded tool payloads, verification,
bounded idempotent retries, agent feedback evidence, tenant-scoped memory,
operator read models, and pluggable job/remediation adapters.

**Adapter-backed or optional:** hosted LLM planning and inference, semantic
embeddings, external vector databases, cloud deployment, secret
managers, external approval systems, promotion/canary systems, and GPU/TPU
support. The local inference fallback is an echo provider for smoke testing, not
an AI model. Configure `AEGIS_AI_DATABASE_URL`, provider pricing, and provider
credentials for production use. The default image intentionally does not install
large model or accelerator packages. The historical multipart prediction route
is not mounted or production-supported; see the
[legacy API status and migration guide](docs/legacy_api.md).

The Alembic history is a single chain. Agent startup applies it in development
and verifies the current revision without upgrading in production. AI knowledge
storage initializes its own tables separately. See
[`DB_MIGRATIONS_README.md`](DB_MIGRATIONS_README.md) and the
[production deployment guide](docs/production-agent-platform.md).

See [`docs/repository-hygiene.md`](docs/repository-hygiene.md) for the
historical patch/diff artifacts and canonical paths.
