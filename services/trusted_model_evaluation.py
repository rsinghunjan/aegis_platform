"""Kubernetes-bound model evaluation and policy-gated DSSE signing.

Run this service as a separately administered workload with narrowly scoped
Kubernetes access and KMS signing permission. It is not a promotion API.
"""
from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from aegis_signing.kms_attestation import KMSAttestation
from services.isolated_model_evaluation import evaluate_classifier
from services.kubernetes_model_supervisor import (
    KubernetesExecutionEvidence,
    KubernetesModelSupervisor,
)
from services.model_evaluation_evidence import (
    PREDICATE_TYPE,
    STATEMENT_TYPE,
    EvaluationEvidenceError,
    EvaluationPolicy,
    validate_evaluation_report,
)


def _image_matches(image: str, digest: str) -> bool:
    return isinstance(image, str) and image.endswith("@sha256:" + digest)


def _format_timestamp(value: datetime) -> str:
    return value.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


class TrustedEvaluationError(ValueError):
    pass


@dataclass(frozen=True)
class SignedEvaluation:
    envelope: dict[str, Any]
    report_bytes: bytes
    artifact_sha256: str
    evaluation_sha256: str
    run_id: str


class TrustedModelEvaluationService:
    """Evaluate one candidate in a verified Kubernetes runtime and sign its evidence."""

    def __init__(
        self,
        *,
        policy: EvaluationPolicy,
        supervisor: KubernetesModelSupervisor,
        signer: KMSAttestation,
    ):
        if (
            not isinstance(policy, EvaluationPolicy)
            or not isinstance(supervisor, KubernetesModelSupervisor)
            or not isinstance(signer, KMSAttestation)
            or supervisor.policy != policy
            or supervisor.namespace != policy.kubernetes_namespace
            or supervisor.runtime_class != policy.kubernetes_runtime_class
            or not _image_matches(supervisor.evaluator_image, policy.evaluator_image_sha256)
            or signer.key_arn != policy.signing_key_arn
        ):
            raise TrustedEvaluationError("trusted policy, runtime, and signing key must match")
        self.policy = policy
        self.supervisor = supervisor
        self._signer = signer

    async def evaluate_and_sign(self, model_bytes: bytes, dataset_bytes: bytes) -> SignedEvaluation:
        if not isinstance(model_bytes, bytes) or not model_bytes:
            raise TrustedEvaluationError("candidate model bytes are required")
        artifact_sha256 = hashlib.sha256(model_bytes).hexdigest()
        try:
            result = await evaluate_classifier(
                model_bytes=model_bytes,
                dataset_bytes=dataset_bytes,
                artifact_sha256=artifact_sha256,
                policy=self.policy,
                evaluator_image=self.supervisor.evaluator_image,
                executor=self.supervisor,
            )
            evidence = result.execution_evidence
            if not isinstance(evidence, KubernetesExecutionEvidence):
                raise TrustedEvaluationError("authenticated Kubernetes execution evidence is required")
            self._validate_execution(evidence)
            validate_evaluation_report(result.report_bytes, self.policy)
        except (EvaluationEvidenceError, ValueError) as exc:
            if isinstance(exc, TrustedEvaluationError):
                raise
            raise TrustedEvaluationError("evaluation did not satisfy trusted policy") from exc

        completed_at = datetime.now(timezone.utc).replace(microsecond=0)
        run_id = str(uuid.uuid4())
        statement = {
            "_type": STATEMENT_TYPE,
            "subject": [{
                "name": self.policy.model_name,
                "digest": {"sha256": artifact_sha256},
            }],
            "predicateType": PREDICATE_TYPE,
            "predicate": {
                "tenant_id": self.policy.tenant_id,
                "dataset_sha256": self.policy.dataset_sha256,
                "evaluator_image_sha256": self.policy.evaluator_image_sha256,
                "policy_sha256": self.policy.sha256(),
                "report_sha256": hashlib.sha256(result.report_bytes).hexdigest(),
                "run_id": run_id,
                "completed_at": completed_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "execution": {
                    "namespace": evidence.namespace,
                    "pod_uid": evidence.pod_uid,
                    "runtime_class": evidence.runtime_class,
                    "node_name": evidence.node_name,
                    "image_id": evidence.image_id,
                    "container_id": evidence.container_id,
                    "started_at": _format_timestamp(evidence.started_at),
                    "finished_at": _format_timestamp(evidence.finished_at),
                },
            },
        }
        payload = json.dumps(
            statement, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
        ).encode("utf-8")
        envelope = self._signer.sign(payload)
        return SignedEvaluation(
            envelope=envelope,
            report_bytes=result.report_bytes,
            artifact_sha256=artifact_sha256,
            evaluation_sha256=hashlib.sha256(payload).hexdigest(),
            run_id=run_id,
        )

    def _validate_execution(self, evidence: KubernetesExecutionEvidence) -> None:
        timestamps = (evidence.started_at, evidence.finished_at)
        if (
            evidence.namespace != self.policy.kubernetes_namespace
            or evidence.runtime_class != self.policy.kubernetes_runtime_class
            or not isinstance(evidence.pod_uid, str) or not evidence.pod_uid
            or not isinstance(evidence.node_name, str) or not evidence.node_name
            or not isinstance(evidence.container_id, str) or not evidence.container_id
            or any(
                not isinstance(timestamp, datetime)
                or timestamp.tzinfo is None or timestamp.utcoffset() is None
                for timestamp in timestamps
            )
            or evidence.started_at > evidence.finished_at
            or evidence.finished_at > datetime.now(timezone.utc)
            or not (
                evidence.image_id == "sha256:" + self.policy.evaluator_image_sha256
                or _image_matches(evidence.image_id, self.policy.evaluator_image_sha256)
            )
        ):
            raise TrustedEvaluationError("Kubernetes execution evidence does not match trusted policy")
