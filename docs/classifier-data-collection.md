# Production classifier data collection specifications

These specifications cover three **operator-assistance** use cases. They are
collection requirements, not evidence that suitable data exists. The small
golden sets and synthetic classifier example in this repository are not
representative production datasets. None of the proposed classifiers is
approved for automated decisions or production deployment.

## Common requirements

- Assign a data owner and a use-case owner. Before collection, document the
  purpose, authorized source and tenant scope, lawful basis, access controls,
  retention, deletion, and privacy review. Obtain necessary approvals before
  accessing or exporting tenant data.
- Keep raw operational data and labeled datasets in approved access-controlled
  storage, not this public repository. Commit only reviewed schemas, collection
  code, and non-sensitive versioned policy. Minimize fields; redact secrets and
  personal information. Hashes alone are not necessarily anonymous: use
  approved keyed pseudonyms for linkage and keep keys separately.
- Store a dataset version and immutable source/snapshot references, collection
  window, schema and label-policy versions, reviewer decisions, processing
  provenance, and split membership. Record permissions and deletion lineage for
  derived records and evaluation results. Missing data or withdrawn permission
  must not be silently treated as a valid example.
- Capture only information available at decision time, with timestamps. Avoid
  outcome fields and post-resolution information as model features. Link
  related records with tenant-scoped pseudonyms; keep related incidents, runs,
  documents, and conversations together when splitting. Use a later,
  untouched held-out period and check for duplicates and leakage.
- Labels must come from an approved, versioned human-review rubric. Record
  reviewer provenance, disagreement and adjudication, including unknown or
  insufficient-evidence outcomes. Do not treat model predictions or
  unreviewed operator actions as ground truth. Select representative examples
  across tenants, environments, event types, time periods and known failure
  modes, subject to access approval; document coverage gaps and sampling bias.
- The use-case owner must approve metrics and thresholds based on decision
  consequences, baseline performance and sufficient held-out examples. Measure
  errors and abstentions, relevant slices and drift; perform group analysis only
  with approved, lawful attributes and privacy safeguards. Set acceptance
  thresholds only after the actual task and data are understood.

Each record should include, at minimum, a pseudonymous record and tenant key,
decision-time snapshot reference and timestamp, source and schema versions,
label/rubric version, review/adjudication status, and split assignment. The
specific features and labels below are candidates for review, not an instruction
to collect raw payloads.

## Incident prioritization

**Decision:** recommend an incident priority to an operator; never automatically
suppress an alert or initiate remediation.

Collect approved historical incident snapshots from the time prioritization was
needed. Candidate features include service, environment, alert class, observed
symptoms, and impact indicators available at that time. The review rubric should
define priority levels in terms of impact and urgency, and include a path for
unknown impact. Capture the adjudicated priority separately from later incident
updates and resolution outcomes.

Include different services, severity levels, noisy alerts, incomplete telemetry,
and resolved and unresolved incidents. Evaluate priority errors, especially
under-prioritization, and abstention by service and environment. Decide how to
handle multiple alerts for one incident without leaking across splits.

## Knowledge-answer reliability

**Decision:** flag a potentially unreliable answer for human review; a flag is
not proof that an answer is correct or incorrect.

Collect authorized answer-time snapshots of the question, answer, cited source
versions and retrieval metadata only when permitted by the privacy review.
Prefer approved redacted excerpts or secured references over copying entire
documents. Reviewers assess whether claims are supported by the cited evidence,
including missing, stale, contradictory or inaccessible sources; preserve an
insufficient-evidence label. Ensure reviewers have authorized access to the
same source versions.

Include cited and uncited answers, varied topics, tenant-specific knowledge,
retrieval failures and prompt-injection-like content. Split by underlying
document and conversation as well as time. Evaluate missed unreliable answers,
false flags, citation coverage and abstention; monitor changes after retrieval,
corpus, prompt or model updates.

## Model-evaluation failure classification

**Decision:** suggest a failure category for an operator to review; never
override a failing evaluation or authorize promotion.

Collect authorized evaluation-time records with a pseudonymous run reference,
evaluation configuration and version, artifact digest, metric outcomes,
sanitized error category and environment metadata. The rubric should distinguish
categories such as data/schema problems, evaluation infrastructure failures,
policy failures and model-quality regressions, with unknown and multi-cause
cases explicitly adjudicated. Do not record credentials, raw stack traces or
model inputs unless separately approved and sanitized.

Sample passing and failing runs, intermittent infrastructure failures, different
model families and evaluation versions. Keep related model versions and
retries together across splits. Evaluate missed failures, category confusion and
abstention, including failure classes with limited examples. A classifier
recommendation must not change the original evaluation result.

## Release boundary

Before any production trial, verify the approved data lineage, privacy controls,
held-out evaluation and model-specific thresholds; establish a human-reviewed
rollout, monitoring and rollback plan. Artifact signing, trusted evaluation
attestations, deployment authorization and actual infrastructure verification
remain separate requirements. See
[`production-agent-platform.md`](production-agent-platform.md) for the current
deployment limitations.
