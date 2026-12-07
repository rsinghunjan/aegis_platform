import asyncio
import base64
import hashlib
import json
from dataclasses import replace
from datetime import datetime, timezone

import pytest

from aegis_signing.kms_attestation import KMSAttestation, SIGNING_ALGORITHM
from services.kubernetes_model_supervisor import (
    KubernetesExecutionEvidence,
    KubernetesInferenceResult,
    KubernetesModelSupervisor,
)
from services.model_evaluation_evidence import (
    EvaluationEvidenceError,
    EvaluationPolicy,
    MetricRequirement,
    validate_evaluation_claims,
)
from services.trusted_model_evaluation import (
    TrustedEvaluationError,
    TrustedModelEvaluationService,
)


KEY_ARN = "arn:aws:kms:us-east-1:123456789012:key/12345678-1234-1234-1234-123456789abc"
IMAGE_DIGEST = "b" * 64
IMAGE = "registry.example/evaluator@sha256:" + IMAGE_DIGEST
MODEL = b"candidate artifact"
DATASET = json.dumps({
    "features": [[1], [2], [3]],
    "labels": ["low", "high", "high"],
    "classes": ["low", "high"],
    "slices": {"overall": [0, 1, 2]},
}, separators=(",", ":")).encode()


class FakeKMS:
    def __init__(self):
        self.payloads = []

    def sign(self, **request):
        self.payloads.append(request)
        return {
            "KeyId": KEY_ARN,
            "SigningAlgorithm": SIGNING_ALGORITHM,
            "Signature": b"x" * 256,
        }

    def verify(self, **request):
        return {
            "KeyId": KEY_ARN,
            "SigningAlgorithm": SIGNING_ALGORITHM,
            "SignatureValid": request["Signature"] == b"x" * 256,
        }


@pytest.fixture
def policy():
    return EvaluationPolicy(
        tenant_id="tenant-a",
        model_name="incident-priority",
        dataset_sha256=hashlib.sha256(DATASET).hexdigest(),
        evaluator_image_sha256=IMAGE_DIGEST,
        signing_key_arn=KEY_ARN,
        kubernetes_namespace="tenant-a-evaluation",
        kubernetes_runtime_class="gvisor",
        max_age_seconds=3600,
        metrics=(MetricRequirement("accuracy", "overall", "minimum", "0.66", 3),),
    )


@pytest.fixture
def service(policy, monkeypatch):
    supervisor = KubernetesModelSupervisor(
        namespace=policy.kubernetes_namespace,
        service_account="model-evaluator",
        runtime_class=policy.kubernetes_runtime_class,
        evaluator_image=IMAGE,
        policy=policy,
        context="approved-cluster",
        kubectl="not-invoked-by-mocked-run",
    )
    now = datetime.now(timezone.utc).replace(microsecond=0)
    evidence = KubernetesExecutionEvidence(
        namespace=policy.kubernetes_namespace,
        pod_uid="11111111-1111-1111-1111-111111111111",
        runtime_class=policy.kubernetes_runtime_class,
        node_name="worker-a",
        image_id=IMAGE,
        container_id="containerd://test",
        started_at=now,
        finished_at=now,
    )

    async def execute(_spec, payload, _handler=None):
        assert set(payload) == {"model", "features"}
        assert base64.b64decode(payload["model"]) == MODEL
        assert payload["features"] == [[1.0], [2.0], [3.0]]
        return KubernetesInferenceResult(["low", "high", "high"], evidence)

    monkeypatch.setattr(supervisor, "execute", execute)
    kms = FakeKMS()
    attestation = KMSAttestation(kms, KEY_ARN)
    verifier = KMSAttestation(kms, KEY_ARN)
    return TrustedModelEvaluationService(policy=policy, supervisor=supervisor, signer=attestation), kms, verifier


def test_signer_binds_kubernetes_execution_artifact_report_and_policy(service, policy):
    signing_service, kms, verifier = service
    result = asyncio.run(signing_service.evaluate_and_sign(MODEL, DATASET))
    assert len(kms.payloads) == 1
    claims = validate_evaluation_claims(
        result.envelope,
        result.report_bytes,
        artifact_sha256=hashlib.sha256(MODEL).hexdigest(),
        policy=policy,
        verifier=verifier,
    )
    assert claims.artifact_sha256 == hashlib.sha256(MODEL).hexdigest()
    assert claims.report_sha256 == hashlib.sha256(result.report_bytes).hexdigest()
    assert claims.kubernetes_namespace == policy.kubernetes_namespace
    assert claims.kubernetes_runtime_class == policy.kubernetes_runtime_class
    assert claims.kubernetes_pod_uid == "11111111-1111-1111-1111-111111111111"
    assert claims.kubernetes_node_name == "worker-a"
    assert result.evaluation_sha256 == claims.statement_sha256


def test_signer_refuses_policy_failure_without_using_kms(service, policy):
    signing_service, kms, _verifier = service
    failing_policy = replace(
        policy,
        metrics=(MetricRequirement("accuracy", "overall", "minimum", "1.1", 3),),
    )
    signing_service.policy = failing_policy
    signing_service.supervisor.policy = failing_policy
    with pytest.raises(TrustedEvaluationError, match="did not satisfy"):
        asyncio.run(signing_service.evaluate_and_sign(MODEL, DATASET))
    assert kms.payloads == []


@pytest.mark.parametrize("evidence_change", [
    {"namespace": "other-tenant"},
    {"runtime_class": "runc"},
    {"image_id": "registry.example/evaluator@sha256:" + "c" * 64},
    {"node_name": ""},
])
def test_signer_refuses_untrusted_runtime_evidence(service, policy, evidence_change):
    signing_service, kms, _verifier = service

    async def invalid_execute(_spec, payload, _handler=None):
        now = datetime.now(timezone.utc)
        evidence = KubernetesExecutionEvidence(
            namespace=policy.kubernetes_namespace, pod_uid="pod-1",
            runtime_class=policy.kubernetes_runtime_class, node_name="worker-a",
            image_id=IMAGE, container_id="containerd://test", started_at=now, finished_at=now,
        )
        return KubernetesInferenceResult(["low", "high", "high"], replace(evidence, **evidence_change))

    signing_service.supervisor.execute = invalid_execute
    with pytest.raises(TrustedEvaluationError, match="execution evidence"):
        asyncio.run(signing_service.evaluate_and_sign(MODEL, DATASET))
    assert kms.payloads == []


def test_validator_rejects_runtime_evidence_not_bound_to_policy(service, policy):
    signing_service, _kms, verifier = service
    result = asyncio.run(signing_service.evaluate_and_sign(MODEL, DATASET))
    other_policy = replace(policy, kubernetes_runtime_class="runc")
    with pytest.raises(EvaluationEvidenceError, match="policy"):
        validate_evaluation_claims(
            result.envelope, result.report_bytes,
            artifact_sha256=hashlib.sha256(MODEL).hexdigest(),
            policy=other_policy, verifier=verifier,
        )
