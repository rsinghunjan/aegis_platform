# Aegis AI workflow

The canonical `production:app` provides a connected, tenant-authorized
knowledge-to-answer workflow alongside the durable agent lifecycle. The
operator UI's **AI Workflows** tab offers the same document-ingest and question
flow as the HTTP API.

## Run the reference workflow

Install and start the control plane:

```bash
python -m pip install -r requirements-control-plane.txt
export AEGIS_ALLOW_DEV_PROVIDERS=true
uvicorn production:app --host 127.0.0.1 --port 8000
```

Agent and AI endpoints fail closed without a configured authorizer that validates
the caller's trusted identity, tenant membership and action. The authorization
actions for this workflow are
`ai_knowledge_write` and `ai_generate`. Follow-up actions also require `execute`,
`read` to inspect, and `approve` to decide a pending step. A tenant ID in a request is a resource
selector, not proof of access.
The default `production:app` has no authorizer or dispatcher unless configured,
so its protected AI/agent routes return 503 without those integrations.
Production startup requires them. See the [runtime configuration
reference](agentic_runtime.md#configuration-reference) for required integration
callbacks and optional environment settings.

The development flag permits local hash embeddings and an echo inference
provider when real providers are unavailable. These do not provide semantic
embeddings or generated answers. Never use the flag in production. Configure
one or more providers to use the unified inference gateway:

```bash
python -m pip install -e '.[ai]'
export AEGIS_LLM_API_KEY='...'
export AEGIS_LLM_MODEL='gpt-4o-mini'
# Optional for an OpenAI-compatible host (the value should include /v1 as needed).
export AEGIS_LLM_BASE_URL='https://api.openai.com/v1'
# Optional ordered fallback chain: openai, anthropic, ollama, vllm, echo.
export AEGIS_INFERENCE_PROVIDERS='openai,ollama'
```

With real providers configured, unset `AEGIS_ALLOW_DEV_PROVIDERS` before
starting the app. The default inference provider is OpenAI-compatible when
credentials and the SDK are available. An explicit `AEGIS_INFERENCE_PROVIDERS`
list is attempted in order; it does not silently add echo. Without an available
real provider or the development flag, startup fails. OpenAI embeddings and LLM
planning are the defaults outside development; set
`AEGIS_LLM_PLANNER_ENABLED=false` to use deterministic planning. Local hash
embeddings are deterministic but not semantically trained. See the [runtime
configuration reference](agentic_runtime.md#configuration-reference).

Once a trusted authorizer is configured, index a tenant document, ask a
question, and (when needed) delete the tenant-owned document. Supply whatever
authentication that authorizer requires; these examples omit credentials:

```bash
curl -X POST http://127.0.0.1:8000/ai/knowledge \
  -H 'Content-Type: application/json' \
  -d '{"tenant_id":"team-a","document":"Aegis protects AI workloads with policy and evidence."}'

curl -X POST http://127.0.0.1:8000/ai/answer \
  -H 'Content-Type: application/json' \
  -d '{"tenant_id":"team-a","query":"How does Aegis protect AI workloads?"}'

curl -X DELETE 'http://127.0.0.1:8000/ai/knowledge/DOCUMENT_ID?tenant_id=team-a'
```

Knowledge documents, chunks, and embeddings are persisted in SQL storage
(`AEGIS_AI_DATABASE_URL`, default `sqlite:///./aegis_ai.db`) with tenant-bound
vector queries. Use PostgreSQL for a shared multi-worker service; schema tables
are initialized idempotently by the application. Every answer writes an
inference audit row containing provider/model, token counts, latency, estimated
cost, status, and SHA-256 request/response fingerprints—not raw prompts or
answers. Set `AEGIS_LLM_INPUT_COST_PER_1K` and
`AEGIS_LLM_OUTPUT_COST_PER_1K` to the deployment's USD price per 1,000 tokens;
the default is zero until rates are configured. The tenant-authorized
`GET /operator/ai/usage?tenant_id=...` endpoint requires the `operator_read`
action and returns bounded usage records.
Document metadata and all generated chunks are committed atomically. Ingestion
serializes quota checks per tenant. SQLite retrieval scans bounded tenant rows;
PostgreSQL uses pgvector cosine distance and creates an HNSW index. Benchmark
retrieval quality and capacity for the deployment's corpus and tenant sizes.

The answer response includes provider/model, token and latency signals,
estimated cost, request ID, and document/chunk citations. Requests are bounded (64,000 document characters,
8,000 query characters, at most 4,096 output tokens, and 100 cached tenant
pipeline objects per process). Default document, character, and chunk quotas
depend on the database backend and can be configured as described below.
Database quotas survive restarts. Storage operations and
retrieval are tenant-filtered; all AI endpoints still require the trusted
injected tenant authorizer. Configure database backups, access controls, and
retention for the knowledge and audit tables as part of deployment operations.
Document deletion requires the `ai_knowledge_write` authorization action and
removes only the selected tenant's document and chunks.

## Governed agent operations and feedback

From a cited answer, the workbench can create a user-specified follow-up goal
using `POST /ai/actions` with `tenant_id`, the answer's `request_id` as
`answer_request_id`, `goal`, and an optional `budget`. The server retrieves the
answer's tenant-scoped citation metadata and response hash from its own audit
store; client-supplied citations are not trusted. Answers with no citations and
older answers without stored citation metadata cannot create an action.
Creating the run does not execute it. The goal is persisted in the agent store;
do not include secrets in it.

Queue planning using `POST /agent/runs/{run_id}/execute`, then inspect
`GET /ai/actions/{run_id}?tenant_id=...`. It includes the source identifiers,
answer hash, plan, and pending approvals. Each planned tool step requires an
authorized human decision through `POST /agent/approvals/{approval_id}/decision`,
including steps normally considered low risk. After approval, queue
`POST /agent/runs/{run_id}/resume` and refresh the action; further steps
require their own approvals. Existing policy denials, sandbox requirements,
plan/capability binding, and other tool checks still apply. The workbench
exposes these operations; the API and workers must register the same intended
tools, and workers must consume the configured queue.

Citation metadata and response hashes are retained without the raw answer.
They establish linkage, not that an answer is grounded, that its sources are
correct, or that a proposed action follows from it. Reviewers must independently
verify the answer and sources. Document deletion removes source text and chunks
but does not erase existing citation identifiers from audit or run evidence;
configure retention and deletion procedures accordingly.

For tool execution, create a durable run with `/agent/runs`, queue it with
`/agent/runs/{run_id}/execute`, then follow it through the operator run,
approval, and evidence endpoints. Execution requires a separately configured
dispatcher and worker with trusted registered tools. The worker policy gate
checks identity, tenant, scopes, risk, budget, and approval before invoking a
tool; tool results are verified against output schemas and acceptance criteria.
See [the runtime guide](agentic_runtime.md) for the state machine, capability
catalog, policy integrations, retries, and worker boundary.

Submit a 1–5 rating for a run's outcome through the feedback endpoint:

```bash
curl -X POST http://127.0.0.1:8000/agent/runs/RUN_ID/feedback \
  -H 'Content-Type: application/json' \
  -d '{"tenant_id":"team-a","rating":4,"note":"Useful answer"}'
```

This endpoint requires the `ai_feedback` authorization action. Feedback is
stored as a hash-chained run evidence entry; it records the rating and a hash of
the optional note, not the note text. Agent output verification and user ratings
provide quality signals, but this implementation does not automatically change
prompts, retrain models, or promote a model based on feedback.

## Shared AI core and operator insights

The `ai_core` package wraps the existing workflow and provides bounded,
durable memory, operation metrics, and advisory policy suggestions.
Knowledge ingestion and answering use this core, and successful agent run
creation, dispatch, feedback, and approval operations add hashed run metadata
to the same tenant-scoped insights. It does not replace the durable agent
runtime or its evidence chain. Run IDs and query text are not stored in this
in-memory layer; query and run identifiers are represented by SHA-256 hashes.

Retrieve the per-tenant summary with the `operator_read` authorization action:

```bash
curl 'http://127.0.0.1:8000/operator/ai/insights?tenant_id=team-a'
```

The response includes answer failure/citation/latency/cost metrics,
recommendations, policy suggestions, and counts of agent lifecycle events.
Suggestions are advisory only and are never applied automatically. Memory and
telemetry are persisted as hash-only metadata events in the `ai_core_events`
table (`AEGIS_AI_CORE_DATABASE_URL`, defaulting to the AI workflow database),
bounded to the newest 500 events per tenant and event kind, so they survive
restarts and are shared by replicas using the same PostgreSQL database. If the
database is unavailable, writes are skipped with a warning and reads fall back
to per-process state so user requests do not fail; insights are then
incomplete. Configure backups and retention for this table like the other AI
tables. The metrics are still simple heuristics, not a full tracing system.

## Usage limits and provider resilience

`/ai/answer` can enforce per-tenant limits before any provider is called. Both
are disabled unless set, and are read from the durable inference audit table so
replicas on a shared database enforce them together:

| Variable | Meaning |
| --- | --- |
| `AEGIS_AI_TENANT_DAILY_BUDGET_USD` | Max estimated spend per tenant per UTC day |
| `AEGIS_AI_TENANT_REQUESTS_PER_MINUTE` | Max requests per tenant in a rolling 60 seconds |

Over-limit requests return `429` with the fixed body
`{"detail": "AI usage limit exceeded"}` and a `Retry-After` header; they write
no audit row and appear as `quota_rejections` in `/operator/ai/insights`. The
budget needs `AEGIS_LLM_INPUT_COST_PER_1K`/`AEGIS_LLM_OUTPUT_COST_PER_1K`
(a warning is logged at startup if they are zero). The check also projects the
request's `max_tokens` at the output rate but ignores retrieved context, so one
call can slightly exceed the budget, and concurrent requests can briefly
overshoot a limit. Treat these as cost guardrails, not exact billing. Limits are
global per deployment; per-tenant overrides are not implemented. Invalid values
fail startup.

The inference router adds, per provider: OpenAI/Anthropic call timeouts
(`AEGIS_INFERENCE_TIMEOUT_SECONDS`, default 30; SDK-internal retries are off),
retries with exponential backoff (`AEGIS_INFERENCE_MAX_RETRIES`, default 1),
and a circuit breaker that skips a provider after
`AEGIS_INFERENCE_BREAKER_FAILURES` consecutive failed requests (default 5, `0`
disables) until `AEGIS_INFERENCE_BREAKER_COOLDOWN_SECONDS` (default 30) passes,
then allows one probe. Retries apply to any provider error, including
non-transient ones, so keep the retry count small. Breaker state is per process.
Ollama and vLLM keep their existing fixed HTTP timeouts. Routers constructed
directly with `ModelRouter([...])` keep the old no-retry, no-breaker behavior.

## Advisory incident investigation

`POST /operator/ai/incidents/investigate` accepts a tenant ID, an incident
report, and an optional `max_tokens` (default 1024). It requires both
`operator_read` and `ai_generate` authorization. For example:

```bash
curl -X POST http://127.0.0.1:8000/operator/ai/incidents/investigate \
  -H 'Content-Type: application/json' \
  -d '{"tenant_id":"team-a","incident":"Database connections are failing."}'
```

Ingest relevant runbooks and incident evidence through `/ai/knowledge` first.
The workflow retrieves only that tenant's indexed knowledge and asks the
configured model for hypotheses, diagnostics, remediation options and risks.
The response includes retrieved document/chunk identifiers in source-number
order, usage, numbered references found in the answer (including out-of-range
references), and the existing lexical grounding check. When no sources are
retrieved it withholds the generated investigation with status
`insufficient_evidence`.

This is advisory only: it does not inspect live systems, execute changes, or
verify that a remedy works. `review_required` is not an approval or a quality
pass. Retrieved sources may be irrelevant, and the lexical grounding heuristic
is not a factuality, safety, citation-entailment, or remediation-correctness
test. It may be disabled by `AEGIS_GROUNDING_MODE=off`. A human must review the
sources and recommendations before acting. Like other inference requests,
incident text and retrieved content are sent to the configured provider; do
not submit secrets or sensitive data without the appropriate provider controls.
The endpoint uses a dedicated incident prompt rather than the promoted general
answer template, and shares existing inference quotas and hash-only audit.

For an investigation with retrieved sources, the incident workbench can create
a governed action using the investigation's request ID and a goal or JSON plan
entered by the operator. The server attaches the tenant-scoped stored citations
and response hash; it does not persist or pass the investigation text to the
planner. Creating the action does not dispatch it. Queue planning separately,
review the plan and sources, and approve or deny each tool step before a
separate resume. A trusted authorizer, principal resolver, dispatcher, worker,
and matching registered tools are required. The `approve` permission must be
restricted to authorized human reviewers by the deployment's identity system.
These controls do not establish that the recommendation or action is correct,
and do not connect live telemetry or validate the effects of remediation.

## Operations and scope

The answer endpoint reports per-request tokens, latency, cost, citations, and
request ID. Durable AI usage/audit records are available in the operator usage
endpoint. Agent runs remain a separate durable lifecycle, with only summary
events reflected in the core; cross-service trace
correlation, provider-specific price catalogs, exact (transactional) budget
enforcement, model evaluation pipelines, and automated feedback loops
remain follow-on work.

For a local, non-production example of training and evaluating a classifier,
see the [synthetic classifier reference](../examples/synthetic_classifier/README.md).
The [collection specifications](classifier-data-collection.md) describe the
data needed for incident, answer-reliability and evaluation-failure assistance.

## AI-native defaults and controls

Real models are required: startup fails without a configured provider. The echo provider and
`local-hash` embeddings are allowed only with `AEGIS_ALLOW_DEV_PROVIDERS=true` (tests/dev).

| Setting | Values | Default |
| --- | --- | --- |
| `AEGIS_LLM_PLANNER_ENABLED` | `true`/`false` | `true` (schema-validated, deterministic fallback) |
| `AEGIS_RERANKER` | `none`, `lexical`, `llm` | `lexical` |
| `AEGIS_GROUNDING_MODE` | `off`, `warn`, `enforce` | `warn` |
| `AEGIS_SAFETY_CLASSIFIER` | `llm`, `heuristic` | `llm` (`heuristic` in dev mode); fails closed |
| `AEGIS_AI_MAX_DOCUMENTS_PER_TENANT` / `_MAX_INDEXED_CHARS_PER_TENANT` / `_MAX_CHUNKS_PER_TENANT` | integers | PostgreSQL (pgvector HNSW) 5000/50M/100000; SQLite 100/256000/512 |
| `AEGIS_PROMPT_REGISTRY_PATH` | file path | in-memory |

Operator endpoints: `GET /operator/ai/improvements`, `GET /operator/ai/improvements/retraining-manifest`,
`GET|POST /operator/ai/prompts`, `POST /operator/ai/prompts/{version}/promote`,
`POST /operator/ai/routing/apply`, `GET /operator/ai/regression-candidates`,
`POST /operator/ai/policy/auto-propose` (replay-tested, human approval still required),
`POST /operator/ai/anomalies/scan`.

Feedback (`/agent/runs/{id}/feedback`) and verification results feed prompt, planner, routing and
retraining candidates. Prompt promotion needs a passing evaluation and an approver. The retraining
manifest is hash-only. `promote_model_if_valid_signed.yml` is intentionally
blocked: its evaluator loads model code and lacks a reviewed production
evaluation policy, artifact-specific approval and verified deployment
attestations. Do not remove the block until those safeguards are implemented.
That workflow records the evaluated artifact's SHA-256 and checks it against
the separately downloaded candidate before signing and registration. The result
file is not independently signed: the workflow's protected execution and audit
artifacts remain part of the trust boundary. This check is not a deployment
authorization or a substitute for artifact signature verification.
Configure the "AI evaluation gate" as a required branch-protection check;
the workflow runs on every pull request. It fails if provider credentials are
missing, either evaluation fails, or the model evaluation is skipped (including
fork pull requests, which cannot access repository secrets). Review and move a
fork contribution to a trusted in-repository branch before running it with
credentials. Only trusted contributors should be able to run code with those
credentials; use a restricted evaluation key and budget.

The bundled golden datasets are examples, not representative customer data.
Their lexical grounding and citation-presence scores do not establish factual
grounding or citation accuracy. Passing this check does not authorize a
production release: privacy-reviewed, representative end-to-end evaluation and
the independent deployment gates in the production guide are still required.
