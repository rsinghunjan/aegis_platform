# Production agent and AI deployment

> **Not production-ready:** The built-in OIDC authorizer checks tenant
> membership but not per-action permissions. Production startup requires an
> injected action-aware authorizer; the example Compose API entry point does
> not provide one and will refuse to start. Complete the environment-specific
> release gates below before deployment.
> The broker must be private and accessible only to trusted publishers:
> worker messages carry execution identity and are not independently signed.

## Single-server Docker Compose

`docker-compose.production.yml` runs the canonical API and its separate agent
worker from the same release image. It uses external PostgreSQL, Redis, OIDC,
and model services; it does not provision them or provide high availability.
Do not use the older `docker-compose.platform.yml` for this runtime.

1. Build and publish the root `Dockerfile` image, including a trusted
   `AEGIS_AGENT_TOOL_MODULE` if agent runs need tools. Register the same tools
   for both API and worker; without them queued plans cannot execute tools.
2. Provision PostgreSQL with the `vector` extension, an authenticated broker
   and result backend, an OIDC issuer, and a model provider. Configure their
   network access, TLS trust, backups, retention, and credentials separately.
3. Copy `docker/production.env.example` to `.env.production` at the repository
   root, restrict file permissions (for example `chmod 600 .env.production`),
   and replace every placeholder. Pin `AEGIS_IMAGE` to an immutable digest.
   The environment file is ignored by Git but remains readable to the host and
   Docker administrators; use your host's secret management controls.
   Set database and broker TLS options and CA certificates for your services.
4. Supply an application entry point that calls `create_app` with a trusted
   action-aware `tenant_authorizer`. The default `production:app` will refuse
   to start in production. Include the entry point in the image and override
   the Compose API command to run `uvicorn your_module:app --host 0.0.0.0
   --port 8000`. Startup also requires a trusted principal resolver,
   an execution dispatcher, PostgreSQL agent, AI and AI-core stores, and
   disabled development providers. When using Celery, set the same nonempty
   `AEGIS_AGENT_QUEUE` on API and worker and configure the worker to consume it.
   Startup initializes the application schemas, so the database identity needs
   the required schema permissions. Coordinate migrations before scaling.
5. Once authorization and the other release gates above are resolved, start and
   inspect the services using the custom application entry point:

   ```bash
   docker compose --env-file .env.production -f docker-compose.production.yml up -d
   docker compose --env-file .env.production -f docker-compose.production.yml ps
   docker compose --env-file .env.production -f docker-compose.production.yml logs agent-worker
   curl --fail http://127.0.0.1:8000/readyz
   ```

The API listens only on the host's loopback interface. For remote access, put a
properly configured TLS-terminating reverse proxy in front of it and restrict
access according to your security requirements. The worker does not expose an
HTTP health endpoint; monitor the worker and queue separately. The API's
readiness endpoint alone does not prove that the worker, identity provider, or
model provider can process requests. Follow the verification steps below.

The provider cost-rate settings
(`AEGIS_LLM_INPUT_COST_PER_1K` and `AEGIS_LLM_OUTPUT_COST_PER_1K`) default to
zero. Set both to the current model/provider rates to make persisted usage
estimates meaningful. These values support attribution; they are not a hard
provider-side spend cap. Configure hard usage limits with the model provider and
cloud account as well.

## Verifying the deployment

1. Confirm API and worker use the same release image, PostgreSQL URL,
   broker, and result backend. Verify the API is ready and the worker consumes
   the configured Celery queue.
2. With valid and invalid OIDC tokens, verify tenant-scoped API requests are
   authorized or rejected as expected; never use caller-supplied tenant headers
   as identity.
3. Submit an agent run in a non-production test tenant and verify it is queued,
   executed once, persisted in PostgreSQL, and visible through the API.
4. Ingest and retrieve a document with the production embedding provider, then
   verify tenant isolation and provider/model/cost audit data.
5. Configure `AEGIS_OTEL_ENABLED=true`, `OTEL_EXPORTER_OTLP_ENDPOINT`, and a
   distinct `AEGIS_SERVICE_NAME` for API and worker. Agent execution messages
   carry W3C `traceparent`; check that the collector links API and worker spans.
6. Configure a scheduled PostgreSQL backup to durable object storage, restore it
   into an isolated database, and run migrations and integration checks against
   the restored copy before relying on the backup.
7. Run provider-backed evaluation with explicit evaluation credentials and
   budget limits. Keep feedback-derived changes human-reviewed: the current
   feedback loop proposes candidates and does not automatically alter prompts
   or models.
8. Configure the GitHub `model-promotion` environment with required reviewers,
   `MLFLOW_TRACKING_URI` and `AEGIS_BASE_URL` variables, and the required
   operator/signing secrets. Verify a signed promotion and audit artifact before
   enabling production promotion.

The Compose example uses placeholder identity endpoints and image coordinates;
replace them for the deployment. CI and local container tests cannot verify
external identity, provider, broker, object-store, monitoring, or signing
credentials. Keep those as explicit environment-specific release gates.
The `Production foundation` CI workflow tests queue routing and Compose
rendering and checks the release image's integration dependencies. Configure it
as a required check in branch protection if it is to gate merges; it does not
replace the deployment-specific verification above.
