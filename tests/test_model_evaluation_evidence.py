import base64
import copy
import hashlib
import json
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import padding, rsa, utils
from sqlalchemy import update

from aegis_signing.kms_attestation import AttestationError, KMSAttestation, SIGNING_ALGORITHM
from agentic.runtime import AgentStore
from services.model_approval_evidence import (
    ModelApprovalEvidenceError, check_approved_evidence, request_evidence_bound_approval,
)
from services.model_approvals import ModelApprovalRow, ModelApprovalStore
from services.model_evaluation_evidence import (
    PREDICATE_TYPE, STATEMENT_TYPE, EvaluationEvidenceError, EvaluationPolicy,
    MetricRequirement, validate_evaluation_claims,
)


KEY_ARN = "arn:aws:kms:us-east-1:123456789012:key/12345678-1234-1234-1234-123456789abc"
OTHER_KEY_ARN = "arn:aws:kms:us-east-1:123456789012:key/87654321-1234-1234-1234-123456789abc"
NOW = datetime(2026, 12, 7, 3, 0, 0, tzinfo=timezone.utc)
ARTIFACT = "a" * 64


class FakeKMS:
    def __init__(self):
        self.key = rsa.generate_private_key(public_exponent=65537, key_size=2048)

    def sign(self, **request):
        signature = self.key.sign(
            request["Message"],
            padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=32),
            utils.Prehashed(hashes.SHA256()),
        )
        return {"KeyId": KEY_ARN, "SigningAlgorithm": SIGNING_ALGORITHM, "Signature": signature}

    def verify(self, **request):
        try:
            self.key.public_key().verify(
                request["Signature"], request["Message"],
                padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=32),
                utils.Prehashed(hashes.SHA256()),
            )
            valid = True
        except InvalidSignature:
            valid = False
        return {"KeyId": KEY_ARN, "SigningAlgorithm": SIGNING_ALGORITHM, "SignatureValid": valid}


@pytest.fixture
def signer():
    return KMSAttestation(FakeKMS(), KEY_ARN)


@pytest.fixture
def policy():
    return EvaluationPolicy(
        tenant_id="tenant-a", model_name="incident-priority", dataset_sha256="b" * 64,
        evaluator_image_sha256="c" * 64, signing_key_arn=KEY_ARN,
        kubernetes_namespace="tenant-a-evaluation", kubernetes_runtime_class="gvisor",
        max_age_seconds=3600,
        metrics=(
            MetricRequirement("accuracy", "overall", "minimum", "0.90", 100),
            MetricRequirement("under-prioritization", "critical", "maximum", "0.05", 20),
        ),
    )


@pytest.fixture
def report():
    return {
        "metrics": [
            {"name": "accuracy", "slice": "overall", "value": 0.9, "samples": 100},
            {"name": "under-prioritization", "slice": "critical", "value": 0.05, "samples": 20},
        ]
    }


def encode(value):
    return json.dumps(value, separators=(",", ":"), sort_keys=True).encode()


def issue(signer, policy, report_bytes, *, mutate=None, artifact_sha256=ARTIFACT):
    statement = {
        "_type": STATEMENT_TYPE,
        "subject": [{"name": policy.model_name, "digest": {"sha256": artifact_sha256}}],
        "predicateType": PREDICATE_TYPE,
        "predicate": {
            "tenant_id": policy.tenant_id,
            "dataset_sha256": policy.dataset_sha256,
            "evaluator_image_sha256": policy.evaluator_image_sha256,
            "policy_sha256": policy.sha256(),
            "report_sha256": hashlib.sha256(report_bytes).hexdigest(),
            "run_id": "evaluation-1",
            "completed_at": "2026-12-07T03:00:00Z",
            "execution": {
                "namespace": policy.kubernetes_namespace,
                "pod_uid": "11111111-1111-1111-1111-111111111111",
                "runtime_class": policy.kubernetes_runtime_class,
                "node_name": "worker-a",
                "image_id": "registry.example/evaluator@sha256:" + policy.evaluator_image_sha256,
                "container_id": "containerd://test",
                "started_at": "2026-12-07T02:59:58Z",
                "finished_at": "2026-12-07T02:59:59Z",
            },
        },
    }
    if mutate:
        mutate(statement)
    return signer.sign(encode(statement))


def validate(signer, policy, envelope, report_bytes, **kwargs):
    return validate_evaluation_claims(
        envelope, report_bytes, artifact_sha256=kwargs.pop("artifact_sha256", ARTIFACT),
        policy=policy, verifier=signer, now=kwargs.pop("now", NOW), **kwargs,
    )


def test_validates_signed_claims_report_and_both_threshold_directions(signer, policy, report):
    report_bytes = encode(report)
    envelope = issue(signer, policy, report_bytes)
    claims = validate(signer, policy, envelope, report_bytes)
    assert claims.tenant_id == "tenant-a"
    assert claims.artifact_sha256 == ARTIFACT
    assert claims.report_sha256 == hashlib.sha256(report_bytes).hexdigest()
    assert claims.policy_sha256 == policy.sha256()
    assert claims.completed_at == NOW
    assert claims.kubernetes_namespace == policy.kubernetes_namespace
    assert claims.kubernetes_runtime_class == policy.kubernetes_runtime_class
    assert validate(signer, policy, envelope, report_bytes, now=NOW + timedelta(seconds=3600))


@pytest.fixture
def evidence_approval(tmp_path, monkeypatch, signer, policy, report, request):
    policy = replace(policy, max_age_seconds=getattr(request, "param", 172800))
    artifact = b"actual model artifact"
    report_bytes = encode(report)
    envelope = issue(signer, policy, report_bytes, artifact_sha256=hashlib.sha256(artifact).hexdigest())
    store = ModelApprovalStore(AgentStore(f"sqlite:///{tmp_path / 'approvals.db'}"))
    store.store.initialize()
    monkeypatch.setattr("services.model_approval_evidence._now", lambda: NOW)
    monkeypatch.setattr("services.model_approvals._now", lambda: NOW.replace(tzinfo=None))
    approval, claims = request_evidence_bound_approval(
        store, artifact_bytes=artifact, envelope=envelope, report_bytes=report_bytes,
        policy=policy, verifier=signer, requested_by="requester",
    )
    args = {
        "tenant_id": policy.tenant_id, "approval_id": approval["approval_id"],
        "artifact_bytes": artifact, "envelope": envelope, "report_bytes": report_bytes,
        "policy": policy, "verifier": signer,
    }
    return store, approval, claims, args


def test_verified_evidence_is_bound_to_approval_and_expires(evidence_approval, monkeypatch):
    store, approval, claims, args = evidence_approval
    assert approval["artifact_sha256"] == claims.artifact_sha256
    assert approval["evaluation_sha256"] == claims.statement_sha256
    assert approval["evaluation_verified"] is False
    with pytest.raises(ModelApprovalEvidenceError, match="does not match"):
        check_approved_evidence(store, **args)
    store.decide("tenant-a", approval["approval_id"], approval["review_sha256"], "reviewer", "approve", "")
    checked = check_approved_evidence(store, **args)
    assert checked.claims == claims and checked.decided_by == "reviewer"
    assert checked.expires_at == NOW + timedelta(hours=24)
    monkeypatch.setattr("services.model_approval_evidence._now", lambda: NOW + timedelta(hours=24))
    with pytest.raises(ModelApprovalEvidenceError, match="not current"):
        check_approved_evidence(store, **args)


def test_evidence_check_rejects_tampering_and_current_policy_changes(evidence_approval):
    store, approval, _claims, args = evidence_approval
    store.decide("tenant-a", approval["approval_id"], approval["review_sha256"], "reviewer", "approve", "")
    with pytest.raises(ModelApprovalEvidenceError, match="signed evaluation evidence is invalid"):
        check_approved_evidence(store, **{**args, "artifact_bytes": b"other"})
    with pytest.raises(ModelApprovalEvidenceError, match="signed evaluation evidence is invalid"):
        check_approved_evidence(store, **{**args, "report_bytes": args["report_bytes"] + b" "})
    with pytest.raises(ModelApprovalEvidenceError, match="tenant"):
        check_approved_evidence(store, **{**args, "tenant_id": "tenant-b"})
    with pytest.raises(ModelApprovalEvidenceError, match="signed evaluation evidence is invalid"):
        check_approved_evidence(
            store, **{**args, "policy": replace(args["policy"], max_age_seconds=1000)},
        )
    other_envelope = issue(
        args["verifier"], args["policy"], args["report_bytes"],
        artifact_sha256=hashlib.sha256(args["artifact_bytes"]).hexdigest(),
        mutate=lambda statement: statement["predicate"].update(run_id="another-run"),
    )
    with pytest.raises(ModelApprovalEvidenceError, match="does not match"):
        check_approved_evidence(store, **{**args, "envelope": other_envelope})
    forged = copy.deepcopy(args["envelope"])
    forged["payload"] = base64.b64encode(b"{}").decode()
    with pytest.raises(ModelApprovalEvidenceError, match="signed evaluation evidence is invalid"):
        check_approved_evidence(store, **{**args, "envelope": forged})
    with store.store.sessions() as session:
        session.execute(
            update(ModelApprovalRow).where(ModelApprovalRow.approval_id == approval["approval_id"])
            .values(requested_by="changed")
        )
        session.commit()
    with pytest.raises(ModelApprovalEvidenceError, match="does not match"):
        check_approved_evidence(store, **args)


def test_unverified_or_denied_approvals_cannot_pass(evidence_approval):
    store, approval, _claims, args = evidence_approval
    store.decide("tenant-a", approval["approval_id"], approval["review_sha256"], "reviewer", "deny", "Rejected")
    with pytest.raises(ModelApprovalEvidenceError, match="does not match"):
        check_approved_evidence(store, **args)
    with pytest.raises(ModelApprovalEvidenceError, match="signed evaluation evidence is invalid"):
        request_evidence_bound_approval(
            store, artifact_bytes=b"wrong artifact", envelope=args["envelope"],
            report_bytes=args["report_bytes"], policy=args["policy"], verifier=args["verifier"],
            requested_by="requester",
        )


@pytest.mark.parametrize("evidence_approval", [3600], indirect=True)
def test_evaluation_can_expire_before_approval(evidence_approval, monkeypatch):
    store, approval, _claims, args = evidence_approval
    store.decide("tenant-a", approval["approval_id"], approval["review_sha256"], "reviewer", "approve", "")
    monkeypatch.setattr("services.model_approval_evidence._now", lambda: NOW + timedelta(seconds=3601))
    with pytest.raises(ModelApprovalEvidenceError, match="signed evaluation evidence is invalid"):
        check_approved_evidence(store, **args)


def test_expiration_is_rechecked_after_verification(evidence_approval, monkeypatch):
    store, approval, _claims, args = evidence_approval
    store.decide("tenant-a", approval["approval_id"], approval["review_sha256"], "reviewer", "approve", "")
    times = iter((NOW, NOW + timedelta(hours=24)))
    monkeypatch.setattr("services.model_approval_evidence._now", lambda: next(times))
    with pytest.raises(ModelApprovalEvidenceError, match="not current"):
        check_approved_evidence(store, **args)


def test_approval_must_follow_evaluation(evidence_approval):
    store, approval, _claims, args = evidence_approval
    store.decide("tenant-a", approval["approval_id"], approval["review_sha256"], "reviewer", "approve", "")
    with store.store.sessions() as session:
        session.execute(
            update(ModelApprovalRow).where(ModelApprovalRow.approval_id == approval["approval_id"])
            .values(created_at=(NOW - timedelta(seconds=1)).replace(tzinfo=None))
        )
        session.commit()
    with pytest.raises(ModelApprovalEvidenceError, match="not current"):
        check_approved_evidence(store, **args)


@pytest.mark.parametrize(("field", "value"), [
    ("tenant_id", "tenant-b"),
    ("dataset_sha256", "d" * 64),
    ("evaluator_image_sha256", "d" * 64),
    ("policy_sha256", "d" * 64),
    ("run_id", ""),
])
def test_signed_claims_must_match_trusted_policy(signer, policy, report, field, value):
    report_bytes = encode(report)
    envelope = issue(
        signer, policy, report_bytes,
        mutate=lambda statement: statement["predicate"].update({field: value}),
    )
    with pytest.raises(EvaluationEvidenceError, match="trusted policy"):
        validate(signer, policy, envelope, report_bytes)


@pytest.mark.parametrize(("field", "value"), [
    ("namespace", "tenant-b-evaluation"),
    ("runtime_class", "runc"),
    ("image_id", "registry.example/evaluator@sha256:" + "d" * 64),
    ("pod_uid", ""),
    ("finished_at", "2026-12-07T03:00:02Z"),
])
def test_execution_evidence_must_match_policy_and_completion(signer, policy, report, field, value):
    report_bytes = encode(report)
    envelope = issue(
        signer, policy, report_bytes,
        mutate=lambda statement: statement["predicate"]["execution"].update({field: value}),
    )
    with pytest.raises(EvaluationEvidenceError, match="execution"):
        validate(signer, policy, envelope, report_bytes)


def test_subject_report_key_and_signature_are_bound(signer, policy, report):
    report_bytes = encode(report)
    envelope = issue(signer, policy, report_bytes)
    with pytest.raises(EvaluationEvidenceError, match="subject"):
        validate(signer, policy, envelope, report_bytes, artifact_sha256="d" * 64)
    with pytest.raises(EvaluationEvidenceError, match="digest mismatch"):
        validate(signer, policy, envelope, report_bytes + b" ")
    with pytest.raises(EvaluationEvidenceError, match="untrusted key"):
        validate(signer, replace(policy, signing_key_arn=OTHER_KEY_ARN), envelope, report_bytes)
    modified = copy.deepcopy(envelope)
    modified["payload"] = base64.b64encode(b"{}").decode()
    with pytest.raises(AttestationError, match="invalid"):
        validate(signer, policy, modified, report_bytes)


@pytest.mark.parametrize("mutate", [
    lambda statement: statement["subject"][0].update({"name": "another-model"}),
    lambda statement: statement["subject"].append(statement["subject"][0]),
    lambda statement: statement.update({"predicateType": "application/json"}),
    lambda statement: statement["predicate"].update({"extra": True}),
])
def test_invalid_or_ambiguous_signed_statement_is_rejected(signer, policy, report, mutate):
    report_bytes = encode(report)
    with pytest.raises(EvaluationEvidenceError):
        validate(signer, policy, issue(signer, policy, report_bytes, mutate=mutate), report_bytes)


def test_duplicate_fields_in_signed_statement_are_rejected(signer, policy, report):
    report_bytes = encode(report)
    payload = b'{"_type":"a","_type":"b","subject":[],"predicateType":"x","predicate":{}}'
    with pytest.raises(EvaluationEvidenceError, match="duplicate JSON field"):
        validate(signer, policy, signer.sign(payload), report_bytes)


@pytest.mark.parametrize(("index", "field", "value", "message"), [
    (0, "value", 0.89, "failed policy"),
    (1, "value", 0.06, "failed policy"),
    (0, "samples", 99, "samples missing"),
    (1, "slice", "other", "samples missing"),
    (0, "value", True, "invalid evaluation metric"),
    (0, "samples", True, "invalid evaluation metric"),
])
def test_required_metrics_and_slices_fail_closed(signer, policy, report, index, field, value, message):
    report["metrics"][index][field] = value
    report_bytes = encode(report)
    with pytest.raises(EvaluationEvidenceError, match=message):
        validate(signer, policy, issue(signer, policy, report_bytes), report_bytes)


@pytest.mark.parametrize("report_bytes", [
    b'{"metrics":[],"metrics":[]}',
    b'{"metrics":[{"name":"accuracy","slice":"overall","value":NaN,"samples":100}]}',
    b'{"metrics":[{"name":"accuracy","slice":"overall","value":1e9999999999999999999,"samples":100}]}',
    b'{"metrics":[{"name":"accuracy","slice":"overall","value":1,"samples":100},'
    b'{"name":"accuracy","slice":"overall","value":1,"samples":100}]}',
])
def test_ambiguous_or_invalid_reports_are_rejected(signer, policy, report_bytes):
    with pytest.raises(EvaluationEvidenceError):
        validate(signer, policy, issue(signer, policy, report_bytes), report_bytes)


def test_expired_future_and_naive_time_are_rejected(signer, policy, report):
    report_bytes = encode(report)
    envelope = issue(signer, policy, report_bytes)
    for now in (NOW - timedelta(seconds=1), NOW + timedelta(seconds=3601), NOW.replace(tzinfo=None)):
        with pytest.raises(EvaluationEvidenceError):
            validate(signer, policy, envelope, report_bytes, now=now)


def test_policy_is_immutable_and_requires_valid_nonempty_metrics(policy):
    with pytest.raises(EvaluationEvidenceError):
        replace(policy, metrics=())
    with pytest.raises(EvaluationEvidenceError):
        replace(policy, metrics=(policy.metrics[0], policy.metrics[0]))
    with pytest.raises(EvaluationEvidenceError):
        replace(policy, max_age_seconds=0)
    with pytest.raises(EvaluationEvidenceError):
        MetricRequirement("accuracy", "overall", "minimum", "NaN", 1)
    changed = replace(policy, metrics=(replace(policy.metrics[0], threshold="0.91"), policy.metrics[1]))
    assert changed.sha256() != policy.sha256()
