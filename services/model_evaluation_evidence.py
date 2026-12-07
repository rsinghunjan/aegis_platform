"""Validate signed evaluation claims against a separately reviewed policy.

This does not establish evaluator isolation, data provenance, approval, or
deployment authorization. No production release path consumes this module.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from typing import Any

from aegis_signing.kms_attestation import KMSAttestation


STATEMENT_TYPE = "https://in-toto.io/Statement/v1"
PREDICATE_TYPE = "https://github.com/rsinghunjan/aegis_platform/attestations/model-evaluation/v2"
POLICY_TYPE = "aegis.model-evaluation-policy/v2"
MAX_REPORT_BYTES = 1024 * 1024
MAX_METRICS = 1024
_DIGEST = re.compile(r"[0-9a-f]{64}")
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,127}")
_DECIMAL = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?")
_TIMESTAMP = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z")


class EvaluationEvidenceError(ValueError):
    pass


def _identifier(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip()) and value == value.strip() and len(value) <= 128


def _digest(value: Any) -> bool:
    return isinstance(value, str) and _DIGEST.fullmatch(value) is not None


@dataclass(frozen=True)
class MetricRequirement:
    name: str
    slice: str
    direction: str
    threshold: str
    min_samples: int

    def __post_init__(self) -> None:
        if (
            not isinstance(self.name, str) or not _NAME.fullmatch(self.name)
            or not isinstance(self.slice, str) or not _NAME.fullmatch(self.slice)
            or self.direction not in ("minimum", "maximum")
            or not isinstance(self.threshold, str) or len(self.threshold) > 128
            or not _DECIMAL.fullmatch(self.threshold)
            or type(self.min_samples) is not int or not 1 <= self.min_samples <= 2**63 - 1
        ):
            raise EvaluationEvidenceError("invalid metric requirement")


@dataclass(frozen=True)
class EvaluationPolicy:
    tenant_id: str
    model_name: str
    dataset_sha256: str
    evaluator_image_sha256: str
    signing_key_arn: str
    kubernetes_namespace: str
    kubernetes_runtime_class: str
    max_age_seconds: int
    metrics: tuple[MetricRequirement, ...]

    def __post_init__(self) -> None:
        if (
            not _identifier(self.tenant_id) or not _identifier(self.model_name)
            or not _digest(self.dataset_sha256) or not _digest(self.evaluator_image_sha256)
            or not isinstance(self.signing_key_arn, str) or not self.signing_key_arn
            or not isinstance(self.kubernetes_namespace, str)
            or not re.fullmatch(r"[a-z0-9](?:[-a-z0-9]*[a-z0-9])?", self.kubernetes_namespace)
            or len(self.kubernetes_namespace) > 63
            or not isinstance(self.kubernetes_runtime_class, str)
            or not re.fullmatch(r"[a-z0-9](?:[-a-z0-9]*[a-z0-9])?", self.kubernetes_runtime_class)
            or len(self.kubernetes_runtime_class) > 63
            or type(self.max_age_seconds) is not int or not 1 <= self.max_age_seconds <= 2**31 - 1
            or not isinstance(self.metrics, tuple) or not 1 <= len(self.metrics) <= MAX_METRICS
            or any(not isinstance(metric, MetricRequirement) for metric in self.metrics)
        ):
            raise EvaluationEvidenceError("invalid evaluation policy")
        identifiers = [(metric.name, metric.slice) for metric in self.metrics]
        if len(identifiers) != len(set(identifiers)):
            raise EvaluationEvidenceError("duplicate metric requirement")

    def sha256(self) -> str:
        policy = {
            "type": POLICY_TYPE,
            "tenant_id": self.tenant_id,
            "model_name": self.model_name,
            "dataset_sha256": self.dataset_sha256,
            "evaluator_image_sha256": self.evaluator_image_sha256,
            "signing_key_arn": self.signing_key_arn,
            "kubernetes_namespace": self.kubernetes_namespace,
            "kubernetes_runtime_class": self.kubernetes_runtime_class,
            "max_age_seconds": self.max_age_seconds,
            "metrics": [
                {
                    "name": item.name, "slice": item.slice,
                    "direction": item.direction, "threshold": item.threshold,
                    "min_samples": item.min_samples,
                }
                for item in self.metrics
            ],
        }
        return hashlib.sha256(
            json.dumps(policy, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()


def _object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise EvaluationEvidenceError("duplicate JSON field")
        result[key] = value
    return result


def _invalid_constant(_value: str) -> None:
    raise EvaluationEvidenceError("non-finite JSON number")


def parse_evaluation_json(raw: bytes, kind: str) -> Any:
    if not isinstance(raw, bytes) or not 0 < len(raw) <= MAX_REPORT_BYTES:
        raise EvaluationEvidenceError(f"invalid {kind} size")
    try:
        return json.loads(
            raw.decode("utf-8"), object_pairs_hook=_object,
            parse_float=Decimal, parse_constant=_invalid_constant,
        )
    except EvaluationEvidenceError:
        raise
    except (UnicodeDecodeError, ValueError, RecursionError, InvalidOperation) as exc:
        raise EvaluationEvidenceError(f"invalid {kind} JSON") from exc


def _has_keys(value: Any, keys: set[str]) -> bool:
    return isinstance(value, dict) and set(value) == keys


def _metrics(report: Any) -> dict[tuple[str, str], tuple[Decimal, int]]:
    if not _has_keys(report, {"metrics"}) or not isinstance(report["metrics"], list):
        raise EvaluationEvidenceError("invalid evaluation report")
    if not 1 <= len(report["metrics"]) <= MAX_METRICS:
        raise EvaluationEvidenceError("invalid evaluation metrics")
    metrics: dict[tuple[str, str], tuple[Decimal, int]] = {}
    for item in report["metrics"]:
        if not _has_keys(item, {"name", "slice", "value", "samples"}):
            raise EvaluationEvidenceError("invalid evaluation metric")
        name, slice_name, value, samples = (
            item["name"], item["slice"], item["value"], item["samples"]
        )
        if (
            not isinstance(name, str) or not _NAME.fullmatch(name)
            or not isinstance(slice_name, str) or not _NAME.fullmatch(slice_name)
            or type(value) not in (int, Decimal) or not Decimal(value).is_finite()
            or type(samples) is not int or not 1 <= samples <= 2**63 - 1
            or (name, slice_name) in metrics
        ):
            raise EvaluationEvidenceError("invalid evaluation metric")
        metrics[(name, slice_name)] = (Decimal(value), samples)
    return metrics


def validate_evaluation_report(report_bytes: bytes, policy: EvaluationPolicy) -> None:
    """Reject malformed reports, missing slices, low sample counts, or failed thresholds."""
    if not isinstance(policy, EvaluationPolicy):
        raise EvaluationEvidenceError("trusted evaluation policy is required")
    report = parse_evaluation_json(report_bytes, "report")
    metrics = _metrics(report)
    for requirement in policy.metrics:
        result = metrics.get((requirement.name, requirement.slice))
        if result is None or result[1] < requirement.min_samples:
            raise EvaluationEvidenceError("required evaluation metric or samples missing")
        value, _samples = result
        threshold = Decimal(requirement.threshold)
        if (
            (requirement.direction == "minimum" and value < threshold)
            or (requirement.direction == "maximum" and value > threshold)
        ):
            raise EvaluationEvidenceError("evaluation metric failed policy")


@dataclass(frozen=True)
class EvaluationClaims:
    tenant_id: str
    model_name: str
    artifact_sha256: str
    dataset_sha256: str
    evaluator_image_sha256: str
    policy_sha256: str
    report_sha256: str
    statement_sha256: str
    run_id: str
    completed_at: datetime
    kubernetes_namespace: str
    kubernetes_pod_uid: str
    kubernetes_runtime_class: str
    kubernetes_node_name: str
    kubernetes_image_id: str
    kubernetes_container_id: str
    execution_started_at: datetime
    execution_finished_at: datetime


def validate_evaluation_claims(
    envelope: Any,
    report_bytes: bytes,
    *,
    artifact_sha256: str,
    policy: EvaluationPolicy,
    verifier: KMSAttestation,
    now: datetime | None = None,
) -> EvaluationClaims:
    """Validate signed claims and thresholds, without authorizing a release.

    The caller must compute artifact_sha256 from the exact candidate bytes.
    Policy and verifier must come from trusted server configuration, not the
    request. The trusted signer must independently enforce evaluator isolation.
    """
    if not isinstance(policy, EvaluationPolicy) or not isinstance(verifier, KMSAttestation):
        raise EvaluationEvidenceError("trusted policy and KMS verifier are required")
    if verifier.key_arn != policy.signing_key_arn or not _digest(artifact_sha256):
        raise EvaluationEvidenceError("untrusted key or invalid artifact digest")
    if now is None:
        now = datetime.now(timezone.utc)
    if not isinstance(now, datetime) or now.tzinfo is None or now.utcoffset() is None:
        raise EvaluationEvidenceError("a timezone-aware verification time is required")
    payload = verifier.verify(envelope)
    statement = parse_evaluation_json(payload, "statement")
    if (
        not _has_keys(statement, {"_type", "subject", "predicateType", "predicate"})
        or statement["_type"] != STATEMENT_TYPE
        or statement["predicateType"] != PREDICATE_TYPE
        or not isinstance(statement["subject"], list) or len(statement["subject"]) != 1
    ):
        raise EvaluationEvidenceError("invalid evaluation statement")
    subject = statement["subject"][0]
    if (
        not _has_keys(subject, {"name", "digest"}) or subject["name"] != policy.model_name
        or not _has_keys(subject["digest"], {"sha256"})
        or subject["digest"]["sha256"] != artifact_sha256
    ):
        raise EvaluationEvidenceError("evaluation subject does not match candidate")
    predicate = statement["predicate"]
    if (
        not _has_keys(predicate, {
            "tenant_id", "dataset_sha256", "evaluator_image_sha256", "policy_sha256",
            "report_sha256", "run_id", "completed_at", "execution",
        })
        or predicate["tenant_id"] != policy.tenant_id
        or predicate["dataset_sha256"] != policy.dataset_sha256
        or predicate["evaluator_image_sha256"] != policy.evaluator_image_sha256
        or predicate["policy_sha256"] != policy.sha256()
        or not _digest(predicate["report_sha256"])
        or not _identifier(predicate["run_id"])
    ):
        raise EvaluationEvidenceError("evaluation claims do not match trusted policy")
    completed = predicate["completed_at"]
    if not isinstance(completed, str) or not _TIMESTAMP.fullmatch(completed):
        raise EvaluationEvidenceError("invalid evaluation completion time")
    try:
        completed_at = datetime.strptime(completed, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    except ValueError as exc:
        raise EvaluationEvidenceError("invalid evaluation completion time") from exc
    age = now.astimezone(timezone.utc) - completed_at
    if age < timedelta(0) or age > timedelta(seconds=policy.max_age_seconds):
        raise EvaluationEvidenceError("evaluation is not current")
    if hashlib.sha256(report_bytes).hexdigest() != predicate["report_sha256"]:
        raise EvaluationEvidenceError("evaluation report digest mismatch")
    validate_evaluation_report(report_bytes, policy)
    execution = predicate["execution"]
    execution_keys = {
        "namespace", "pod_uid", "runtime_class", "node_name", "image_id",
        "container_id", "started_at", "finished_at",
    }
    if (
        not _has_keys(execution, execution_keys)
        or execution["namespace"] != policy.kubernetes_namespace
        or execution["runtime_class"] != policy.kubernetes_runtime_class
        or not _identifier(execution["pod_uid"])
        or not _identifier(execution["node_name"])
        or not isinstance(execution["image_id"], str)
        or not (
            execution["image_id"] == "sha256:" + policy.evaluator_image_sha256
            or execution["image_id"].endswith("@sha256:" + policy.evaluator_image_sha256)
        )
        or not _identifier(execution["container_id"])
    ):
        raise EvaluationEvidenceError("execution evidence does not match trusted policy")
    execution_times = []
    for key in ("started_at", "finished_at"):
        value = execution[key]
        if not isinstance(value, str) or not value.endswith("Z"):
            raise EvaluationEvidenceError("invalid execution timestamp")
        try:
            parsed = datetime.fromisoformat(value[:-1] + "+00:00")
        except ValueError as exc:
            raise EvaluationEvidenceError("invalid execution timestamp") from exc
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            raise EvaluationEvidenceError("invalid execution timestamp")
        execution_times.append(parsed.astimezone(timezone.utc))
    if (
        execution_times[0] > execution_times[1]
        or execution_times[1] > completed_at
        or now.astimezone(timezone.utc) < execution_times[1]
    ):
        raise EvaluationEvidenceError("execution timestamps are inconsistent")
    return EvaluationClaims(
        tenant_id=policy.tenant_id, model_name=policy.model_name,
        artifact_sha256=artifact_sha256, dataset_sha256=policy.dataset_sha256,
        evaluator_image_sha256=policy.evaluator_image_sha256,
        policy_sha256=policy.sha256(), report_sha256=predicate["report_sha256"],
        statement_sha256=hashlib.sha256(payload).hexdigest(),
        run_id=predicate["run_id"], completed_at=completed_at,
        kubernetes_namespace=execution["namespace"],
        kubernetes_pod_uid=execution["pod_uid"],
        kubernetes_runtime_class=execution["runtime_class"],
        kubernetes_node_name=execution["node_name"],
        kubernetes_image_id=execution["image_id"],
        kubernetes_container_id=execution["container_id"],
        execution_started_at=execution_times[0],
        execution_finished_at=execution_times[1],
    )
