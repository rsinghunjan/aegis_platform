# Production agent and AI deployment

> **Not production-ready:** Configuration rendering and isolated image smoke
> checks do not verify a deployment. External services, trusted evaluation and
> approval evidence, signed deployment attestations, deployment and rollback
> integration, recovery, and end-to-end authorization still require validation.
> Prompt management and routing changes are disabled
> in production because their state is not tenant-isolated.
> The broker must be private and accessible only to trusted publishers:
> worker messages carry execution identity and are not independently signed.

## Single-server Docker Compose

`docker-compose.production.yml` runs the canonical API and its separate agent
worker from the same release image. It uses external PostgreSQL, Redis, OIDC,
and model services; it does not provision them or provide high availability.
Do not use the older `docker-compose.platform.yml` for this runtime.
The [EKS, RDS and ElastiCache foundation](../infra/terraform/eks-foundation/README.md)
prepares infrastructure only; it does not deploy this application or satisfy
the release gates below.

1. Build and publish the root `Dockerfile` image, including a trusted
   `AEGIS_AGENT_TOOL_MODULE` if agent runs need tools. Register the same tools
   for both API and worker; without them queued plans cannot execute tools.
2. Provision PostgreSQL with the `vector` extension, an authenticated broker
   and result backend, an OIDC issuer, and a model provider. Configure their
   network access, TLS trust, backups, retention, and credentials separately.
   Apply the agent database migrations as a separate, reviewed deployment step
   using `DATABASE_URL="$AEGIS_AGENT_DATABASE_URL" python -m scripts.db_migrate`.
   The reviewed model-approval evidence migrations include revisions `0010`
   and `0011`; apply them before using verified approval records.
   API and agent-worker startup verify the agent migration revision in
   production; they do not upgrade it. AI storage currently initializes its
   own tables, so its DDL permissions and migration process need separate review.
3. Copy `docker/production.env.example` to `.env.production` at the repository
   root, restrict file permissions (for example `chmod 600 .env.production`),
   and replace every placeholder. Pin `AEGIS_IMAGE` to an immutable digest.
   The environment file is ignored by Git but remains readable to the host and
   Docker administrators; use your host's secret management controls.
   Set database and broker TLS options and CA certificates for your services.
   Production startup requires PostgreSQL URLs with `sslmode=verify-full`,
   trusted identity and tenant authorization, an agent dispatcher, and no
   development AI providers or automatic agent migrations. The default Celery
   dispatcher also requires a queue, TLS-protected broker and configured result
   backend; Redis URLs must include `ssl_cert_reqs=required`. Configure and
   verify transport security for any other result backend separately.
   Configured AI-core and memory database URLs must also use verified PostgreSQL
   TLS. Mount a reviewed model release catalog at the host path configured by
   `AEGIS_MODEL_RELEASE_CATALOG_HOST_PATH`; the Compose configuration requires
   this mount and an invalid configured catalog fails API startup. Other
   deployments can omit the resolver, but model approvals then fail closed.
   The API uses the AWS SDK default credential chain, so
   provide a workload/instance identity with only required S3 version-read and
   KMS verification permissions.
4. Configure the authorization sources described below. A custom authorizer
   requires an application entry point calling `create_app` with a trusted
   `tenant_authorizer`; include it in the image and override the Compose API
   command to run `uvicorn your_module:app --host 0.0.0.0 --port 8000`.
   Startup also requires a trusted principal resolver, an execution dispatcher,
   PostgreSQL agent, AI and AI-core stores, and
   disabled development providers. OIDC issuer and JWKS URLs must use HTTPS
   in production. When using Celery, set the same nonempty `AEGIS_AGENT_QUEUE`
   on API and worker and configure the worker to consume it.
5. Once authorization and the other release gates above are resolved, start and
   inspect the services:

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

## Authorization

Set `AEGIS_AUTHORIZATION_SOURCES` to one or more of `oidc`, `opa`, and `custom`,
comma-separated. Every selected source must explicitly allow the request;
denials return 403 and policy-service failures return 503. If unset, an injected
custom authorizer is used, otherwise configured OIDC is used. Missing sources
fail production startup. The `custom` source requires an injected
`tenant_authorizer`; a trusted principal resolver is always required in
production. When `oidc` is selected, the OIDC resolver supplies the principal
for all selected sources and a separate injected resolver is not accepted.

OIDC requires the verified tenant claim (`AEGIS_OIDC_TENANT_CLAIM`, default
`tenant_id`) to contain the requested tenant and an exact `aegis:<action>` scope.
Actions are `read`, `execute`, `approve`, `operator_read`, `ai_knowledge_write`,
`ai_generate`, `ai_feedback`, `ai_policy_propose`, `model_approval_create`,
`model_approval_read`, and `model_approval_decide`. Scopes apply to every
tenant in the claim; use tenant-specific tokens or an additional policy source
when permissions differ by tenant. Configure the identity provider to issue
only appropriate scopes, especially `aegis:approve`.

For `opa`, set `AEGIS_AUTHORIZATION_OPA_URL` to an HTTPS OPA decision endpoint
(loopback HTTP is allowed for a local sidecar). Optionally set
`AEGIS_AUTHORIZATION_OPA_TOKEN` and `AEGIS_AUTHORIZATION_OPA_TIMEOUT_SECONDS`.
The POST body is `{"input":{"tenant_id":"...","action":"...","principal":{...}}}`;
the principal contains the trusted ID, role, environment and scopes, not the
bearer token. OPA must return `{"result":true}` or `{"result":false}`.
The policy must enforce both tenant membership and action permissions when OPA
is used alone. Resource IDs are not supplied, so resource-specific authorization
requires an application-provided authorizer. Review and test the deployed OPA
policy; a configured endpoint alone does not establish a safe policy.

## Verifying the deployment

1. Confirm API and worker use the same release image, PostgreSQL URL,
   broker, result backend, and `AEGIS_AGENT_QUEUE`. The API dispatches agent
   tasks to that queue; the worker's `--queues` option must match it. Verify the
   API is ready and the worker consumes the configured Celery queue.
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
   the restored copy before relying on the backup. The PostgreSQL backup and
   restore CI smoke test exercises a disposable pgvector database and validates
   restored agent evidence, memory, and tenant-scoped knowledge. It does not test
   the deployment's backup schedule, object storage, credentials, or recovery time.
7. Run provider-backed evaluation with explicit evaluation credentials and
   budget limits. Keep feedback-derived changes human-reviewed: the current
   feedback loop proposes candidates and does not automatically alter prompts
   or models.
8. The signed-promotion workflow remains blocked: tenant-scoped approval records
   now bind verified artifact and evaluation digests, but trusted isolated
   evaluation and signing are not verified live, and deployment integration is
   not implemented. Do not enable production promotion until the complete path
   is independently verified. The existing legacy workflow's local signing keys
   and GitHub environment approval are not a substitute for these controls.
   The separate legacy governance promotion endpoint is disabled, and legacy
   MLflow registration and serving-reference helpers fail closed in production.
   Do not expose other legacy services or use their registry files as a
   production deployment gate.

The `aegis_signing.kms_attestation` module provides a DSSE signing and
verification primitive for in-toto payload bytes using an explicitly pinned
AWS KMS asymmetric key ARN and `RSASSA_PSS_SHA_256`. Use an RSA KMS
`SIGN_VERIFY` key, workload identity, and separately scoped signing and
verification IAM permissions; do not grant signing permission to evaluation
jobs running untrusted model code. The module is not wired to promotion or
deployment. A valid signature authenticates the bytes and key only: it does
not validate the statement, artifact digest, evaluator isolation, data, policy,
tenant, approval, or deployment target. A future release gate must validate
all of those independently and guard against replay before trusting the
evidence. The KMS key, IAM configuration, and live integration have not been
verified.

`services.model_evaluation_evidence` additionally checks a signed in-toto
evaluation statement and report against a separately supplied, immutable
per-tenant/model policy. The policy pins the dataset digest, evaluator image
digest, KMS key, Kubernetes namespace and runtime class, freshness limit, and
required per-slice metric thresholds and sample counts. The verifier checks the
candidate digest, exact report digest, Kubernetes execution fields and each
threshold; it rejects missing, stale, malformed, or conflicting evidence. The
candidate digest must be computed from the actual artifact bytes
by trusted code and rechecked at deployment. Policies must be reviewed and
loaded from trusted server configuration, never supplied by a promotion caller.

The signed DSSE payload is an in-toto v1 statement with exactly one subject:
the policy's model name and the candidate SHA-256. Its predicate type is
`https://github.com/rsinghunjan/aegis_platform/attestations/model-evaluation/v2`;
the predicate contains
`tenant_id`, `dataset_sha256`, `evaluator_image_sha256`, `policy_sha256`,
`report_sha256`, `run_id`, UTC `completed_at` in second-resolution
`YYYY-MM-DDTHH:MM:SSZ` form, and an `execution` record containing the expected
namespace and runtime class, pod UID, node name, container image ID, container
ID, and Kubernetes start and finish timestamps. `EvaluationPolicy.sha256()`
hashes the canonical policy configuration, including the expected Kubernetes
namespace and runtime class, decimal-string thresholds, and required sample
counts. The separately supplied report is UTF-8 JSON with a `metrics` array;
each entry has `name`, `slice`, numeric `value`, and integer `samples`. Duplicate
JSON keys or duplicate name/slice pairs are rejected. The reported statement
digest is the SHA-256 of the signed payload bytes, not of its DSSE envelope.

The validator checks signed claims, report thresholds, and the bound Kubernetes
execution fields against the independently configured policy. This is
meaningful only if the signing identity and verifier trust the control plane
and node runtime, restrict pod administration, and prevent unauthorized use
of the signing identity. It does not prove that the dataset was privacy-reviewed
or representative, or protect against compromise of that infrastructure.
Evaluation evidence is connected to tenant-scoped model approval, but not to
deployment. Approval remains non-authorizing until a separate release gate
revalidates it immediately before deployment.

The experimental `services.isolated_model_evaluation` supervisor runs
numeric-feature joblib classifier inference through either the Docker gVisor
executor or the Kubernetes supervisor described below, then computes per-slice
accuracy outside the model process. It passes only model
bytes and features into the sandbox, not labels, class lists, slice membership,
signing credentials, or deployment credentials. The dataset is bounded UTF-8
JSON with `features`, `labels`, `classes`, and `slices`; its exact bytes must
match the trusted policy's dataset digest. Ensure features cannot themselves
reveal labels, and protect the dataset and aggregate reports under the approved
privacy policy. Predictions are validated against the approved class list and
are not returned by the evaluator. Accuracy is rounded down to 12 decimal
places to avoid overstating results. Policies requiring other metrics fail
closed; this evaluator does not yet cover all required use-case metrics.

Build `docker/Dockerfile.model-evaluator` from reviewed dependencies, verify the
image and its supply chain, and configure its immutable, platform-specific
digest in the reviewed policy. The Docker executor requires a preloaded image,
gVisor `runsc`, no network, a read-only root filesystem, a non-root user and
resource limits. The ordinary API and agent worker must not receive signing or
deployment credentials. Docker's default runtime is not a substitute for gVisor. This
environment has not validated a real gVisor deployment; do not use this
experimental component on sensitive data or for production release until its
host, runtime, cleanup, data handling, and trust boundaries have been verified.

### Preparing evaluation and signing identities

The [IRSA trust template](../infra/aws/model-release-irsa-trust.example.json)
and separate [sign](../infra/aws/model-evaluation-sign.example.json) and
[verify](../infra/aws/model-evaluation-verify.example.json) IAM policy templates
are examples for review, not deployable configuration. They create nothing.
Before use, replace every placeholder with the actual partition, account,
region, EKS OIDC issuer and provider ARN, namespace, service account, and
explicit KMS key ARN. Create separate roles and separate trust policies for
the signer and verifier; each trust policy must pin the exact service account
subject and `sts.amazonaws.com` audience. The policies allow only the indicated
KMS operation and `RSASSA_PSS_SHA_256` on the specified key. Review the KMS
key policy, other IAM grants and policies, and organization controls as well:
an identity policy by itself does not establish exclusive access.

The signer role must not be assigned to the evaluator pod or untrusted model
processes. The planned trusted evaluation service is a separate, restricted
workload that coordinates Kubernetes inference and holds the signing identity;
do not give that identity to the API, general agent worker, or evaluator pod.
Configure the evaluator service account with no signing, deployment, or other
unnecessary credentials; prevent access to node-instance credentials and other
workload identities. Disable automatic
service-account token mounting where it is not required, and do not annotate
the evaluator service account with the signer role. Restrict who can create or
modify pods, service accounts, role bindings, role trust, and key policies:
anyone able to run a pod as the signer service account may be able to sign.
Separate tenant identities and data access as required by the reviewed policy.

These templates are not themselves a trusted signing service. Do not attach
the signing policy to an evaluator or general-purpose worker. The Docker
executor invokes Docker with `runsc`; do not mount a host Docker socket into a
Kubernetes workload as a shortcut.

The experimental Kubernetes supervisor streams model bytes and features directly
over an authenticated Kubernetes API connection instead of storing them in
Kubernetes objects. The evaluator image includes an experimental
`services.kubernetes_model_sandbox_runner` entrypoint: it reads one UTF-8 JSON
request terminated by a newline, bounded to 16 MiB including the newline, then
returns the existing sandbox response without waiting for stdin to close. The
request has the existing `payload` and `environment` structure; it requires an
empty environment and only `model` and `features` payload fields. The
supervisor keeps labels, slices, and credentials outside the inference
container. This entrypoint alone does not provide network isolation or
authenticated execution evidence. The cluster must enforce network isolation.
The model's output and stderr may contain sensitive feature data;
protect and limit access to Kubernetes logs and stream captures.

`services.kubernetes_model_evaluation.build_inference_pod` prepares, but does
not create, a single-use pod specification for that entrypoint. It pins the
image digest to the trusted evaluation policy and specifies a runtime class,
non-root identity, read-only root filesystem, dropped capabilities, resource
limits, and disabled automatic service-account token mounting. It puts no model
or dataset bytes into the pod specification. Namespace, service account,
runtime class, and policy must come from trusted server configuration, with
namespace access restricted per tenant. The function does not verify the
cluster, runtime, admission mutations, node, or image.

`services.kubernetes_model_supervisor.KubernetesModelSupervisor` uses a trusted
local `kubectl` binary and explicitly configured context to create and inspect
a single-use pod, attach a bounded request, and retrieve bounded output. It
checks the admitted pod, UID, image ID, container status and exit code, then
requests deletion with a UID precondition. `evaluate_classifier` can use it
when explicitly supplied with the same trusted policy and image; it is not
wired to an API or promotion. Restrict supervisor RBAC to the required pod
creation, retrieval, watch, attach and deletion operations in its dedicated
tenant namespace. Only trusted administrators may alter the namespace,
service account, pod, node, admission controls or policies. General-purpose API
and worker workloads must not receive signing or deployment permissions; only
the dedicated trusted evaluation service is intended to hold the KMS signing
identity described below.

Deletion is asynchronous and does not by itself prove container termination.
If creation succeeds but its response is lost, the supervisor has no trusted
UID for deletion: it logs `kubernetes_inference_creation_uncertain`, sends no
model data, and the pod's deadline eventually stops it. Monitor and reconcile
these pods and failed deletions. The supervisor has only been exercised with a
simulated Kubernetes client; it has not been validated against a live cluster.

`services.trusted_model_evaluation.TrustedModelEvaluationService` is an
experimental signing boundary: it accepts the exact candidate and held-out
dataset bytes, requires the Kubernetes supervisor and signer to match the
trusted policy, verifies the returned Kubernetes run identity and image digest,
rechecks report thresholds, then signs an in-toto DSSE statement binding the
artifact, policy, report, and runtime evidence. A failed metric or missing
Kubernetes execution record does not call KMS. It is not exposed through an
API, does not consume human approvals, and grants no deployment authority.
Deploy it only as a dedicated, separately administered workload; its identity
needs KMS `Sign` plus narrowly scoped namespace pod access, while the inference
pod receives neither signer credentials nor labels. Do not share its KMS
identity with API, worker, evaluator, or model code.

The service relies on the Kubernetes API and independently verified cluster
administration and worker runtime for execution evidence. Pod `runtimeClassName`
and reported image ID are not hardware attestations. Node/runtime verification,
network and metadata isolation, signer workload deployment and IAM policy,
durable evidence retention, and live end-to-end testing remain unverified.
Consequently this signer is experimental evidence generation only and does not
unblock model promotion.

The pod specification alone cannot disable networking, prevent node credential
access, or enforce a process limit. Before any untrusted model is run, enforce
and test default-deny network policy and metadata access restrictions, a
per-pod PID limit, admission and namespace controls, and a service account
without workload-identity annotations or other credentials. Verify the actual
admitted pod and node runtime independently; do not assume that disabling
automatic token mounting prevents an identity webhook or other credential
injection. Kubernetes temporary volumes also do not inherit the Docker runner's
`noexec` mount option; review and test that difference.

The experimental signer relies on the Kubernetes control plane and
independently verified worker nodes for run identity and runtime configuration,
provided their administration and workload access are restricted. A configured
`RuntimeClass` or an image reference alone does not prove that the intended
isolated runtime and image actually executed.

### Planned model release controls

The initial production use cases are incident prioritization, knowledge-answer
reliability, and model-evaluation failure classification. Representative,
privacy-reviewed datasets still need to be collected for all three; their
reviewed evaluation policies and thresholds must be specific to the use case.
See [classifier data collection](classifier-data-collection.md). The synthetic
reference data cannot authorize a production release.

The planned KServe target uses Knative serverless mode and a dedicated
namespace for each tenant, selected from trusted server-side configuration
rather than a caller-supplied namespace.
Namespace isolation also requires appropriate Kubernetes RBAC, network, storage,
and workload-identity controls; a namespace by itself is not a complete security
boundary. Releases require tenant-scoped human approval bound to the exact
artifact and trusted evaluation evidence. A canary must be reviewed by a human
before a separate approval can move it to full traffic; the review must include
the actual canary metrics and deployment state. KServe routes the first revision
of a service 100% of its traffic, so this adapter must refuse a rollout unless
an independently verified, approved stable revision already exists. Bootstrap
of an initial stable revision is not implemented.

Model artifacts are planned to come from versioned Amazon S3 objects. A future
trusted controller must request the exact approved bucket, key, and version ID,
verify the downloaded artifact's SHA-256 before serving, and use tenant-scoped
workload identity and storage permissions. A versioned bucket or a KServe
`storageUri` alone does not establish that the approved version was fetched or
that its contents match the approved digest. The in-memory
`services.s3_model_artifacts.read_verified_model_version` helper requests an
exact, non-null S3 version and expected bucket owner, enforces a caller-supplied
size limit, and verifies the returned version and digest. The caller must take
the bucket, key, version, owner, digest, and size limit from trusted
tenant-authorized configuration and grant only the needed `s3:GetObjectVersion`
permissions.

`python -m services.verified_model_materializer` is a fetch-job entrypoint for
a separately isolated trusted workload. It downloads and verifies the entire
exact version before atomically publishing a new read-only file in an existing
absolute output directory; an existing destination is never replaced. Its
arguments must be selected by a trusted controller from current approved
metadata, not from inference requests. The job still needs a tenant-scoped
identity, a carefully permissioned volume supporting hard links, and a
dedicated path inaccessible to other writers. The predictor must mount the
verified volume read-only and must not receive the fetch job's credentials.
File mode alone does not protect against privileged or volume-level writers.
The controller, job provisioning, predictor mounting, and independent
verification of the bytes actually served are not implemented or validated on
KServe; the entrypoint alone does not authorize or perform deployment.

Define and review monitoring
thresholds, rollout windows, and rollback criteria for each deployment before
enabling this workflow. The deployment adapter, trusted evaluation, canary
approval, monitoring, and rollback are not yet implemented.

`services.model_canary_evidence` provides an experimental, point-in-time
Prometheus canary assessment, not an approval or rollout gate. It requires a
trusted per-tenant/model policy with an explicit observation duration, minimum
request count, and metric thresholds; there are no default thresholds. The
Prometheus queries must retain the exact `namespace` and `revision` labels,
include both `$NAMESPACE` and `$REVISION` placeholders, and return a single
instant-vector series. No/multiple series, warnings, insufficient requests,
invalid values and failed thresholds reject the assessment. Its review hash
binds the snapshot to the policy and observations, but is not a human decision.

The configured HTTPS endpoint, authentication, TLS trust, PromQL expressions,
and revision start time must come from trusted server-side configuration and
the verified deployment controller, not an API caller. A successful instant
query does not prove scrape freshness or complete coverage: queries must
explicitly account for scrape age, counter resets, monitoring gaps, the full
rollout window and the relevant traffic; review and test those queries against
the deployed metrics. This helper is not connected to the release catalog,
KServe, or a human-review API. Do not use it to authorize traffic changes.

The `POST /models/approvals` request's artifact and evaluation digests are
selectors, not trusted claims. The canonical application loads a
`model_approval_evidence_resolver` from the JSON file configured by
`AEGIS_MODEL_RELEASE_CATALOG`; an injected resolver remains available to
custom application entry points. Each release entry maps the authenticated
tenant/model/digests to the exact S3 bucket, key, non-null version, expected
owner and size limit, signed evaluation envelope and report, current policy,
and pinned KMS verifier. The API fetches that exact artifact version, checks
its digest, verifies signed evaluation claims and thresholds, and creates a
pending approval only if both requested digests match. Invalid configured
catalogs fail API startup; absent resolvers, unknown releases and unverifiable
evidence fail closed at the approval API. Never derive artifact locators,
policies, or KMS keys from caller input.
The example catalog is intentionally empty; populate it only with reviewed
release evidence. Keep the mounted file outside the image and writable only by
trusted release administrators.

The catalog format is versioned JSON: top-level `schema_version` (currently
`1`), `aws_region`, and `releases`. Each release has `tenant_id`, `model_name`,
`artifact_sha256`, `evaluation_sha256`, an `artifact` object containing
`bucket`, `key`, `version_id`, `expected_bucket_owner`, and `max_bytes`, the
signed `evaluation_envelope`, base64 `evaluation_report_base64`, and a complete
`policy`. The policy includes tenant/model identity, dataset and evaluator
image digests, signing-key ARN, Kubernetes namespace/runtime class, freshness
limit, and per-slice metric requirements. All entries for the same tenant and
model must contain the same current policy; conflicting policies are rejected.
The catalog is loaded at process creation, so a change requires coordinated
restart of every API replica. Until all replicas are restarted they may enforce
different snapshots; prevent approval decisions during that transition.

Verified approval details retain the exact S3 version and signed evaluation
envelope and report for tenant-authorized human review. Protect these records
with appropriate database access and retention controls; reports may contain
sensitive aggregate information. `evaluation_verified` records that this
verification succeeded at creation, not that evidence remains current.
Approvers must use the review hash; approval decisions are tenant- and
action-scoped, and an `approve` re-fetches the exact artifact and revalidates
the current evidence before atomically recording the decision. Legacy or
unverified approval records cannot be approved. Every response keeps
`authorizes_deployment: false`: no endpoint consumes decisions for promotion.
Configure identity and authorization so only intended human reviewers can exercise
`aegis:model_approval_decide`;
the API records a trusted principal but cannot prove a person reviewed it.

`services.model_approval_evidence` provides internal, point-in-time checks:
`check_s3_approved_evidence` re-fetches the recorded exact S3 version and
`check_approved_evidence` verifies artifact bytes, the signed report, current
policy, review hash, tenant, approved decision, and 24-hour expiry. It accepts
only records created after the signed evaluation completed. No deployment gate
currently consumes these checks. A future gate must defend against concurrent
changes and replay, verify the exact artifact that will be served, and enforce
canary review and rollback controls. These checks are not deployment
authorization or reservations.

The Compose example uses placeholder identity endpoints and image coordinates;
replace them for the deployment. CI and local container tests cannot verify
external identity, provider, broker, object-store, monitoring, or signing
credentials. Keep those as explicit environment-specific release gates.
The `Production foundation` CI workflow tests queue routing and Compose
rendering and checks the release image's integration dependencies. Configure it
as a required check in branch protection if it is to gate merges; it does not
replace the deployment-specific verification above.
