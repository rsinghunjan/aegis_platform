"""Split untrusted model inference from trusted held-out accuracy scoring.

The gVisor execution boundary and evaluator image must be independently
verified before use with sensitive data. This does not authorize promotion.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import math
import re
from dataclasses import dataclass
from decimal import Decimal, ROUND_FLOOR, localcontext
from typing import Any

from agentic.oci_sandbox import GVisorSandboxExecutor
from agentic.runtime import ToolSpec
from services.model_evaluation_evidence import (
    MAX_REPORT_BYTES, EvaluationEvidenceError, EvaluationPolicy, parse_evaluation_json,
)
from services.kubernetes_model_supervisor import (
    KubernetesExecutionEvidence, KubernetesInferenceResult, KubernetesModelSupervisor,
)


MAX_MODEL_BYTES = 8 * 1024 * 1024
MAX_ROWS = 4096
MAX_COLUMNS = 1024
MAX_CLASSES = 1024
MAX_SLICES = 1024
_IMAGE = re.compile(r"[a-z0-9][a-z0-9._:/-]*@sha256:([0-9a-f]{64})")


class IsolatedEvaluationError(ValueError):
    pass


def validate_evaluator_image(evaluator_image: str, policy: EvaluationPolicy) -> None:
    if not isinstance(policy, EvaluationPolicy):
        raise IsolatedEvaluationError("trusted evaluation policy is required")
    match = _IMAGE.fullmatch(evaluator_image) if isinstance(evaluator_image, str) else None
    if not match or match.group(1) != policy.evaluator_image_sha256:
        raise IsolatedEvaluationError("evaluator image digest mismatch")


@dataclass(frozen=True)
class EvaluationResult:
    artifact_sha256: str
    dataset_sha256: str
    policy_sha256: str
    report_bytes: bytes
    execution_evidence: KubernetesExecutionEvidence | None = None


def _label(value: Any) -> bool:
    return (
        type(value) is int and -(2**63) <= value < 2**63
    ) or (
        isinstance(value, str) and 0 < len(value) <= 128
    )


def _parse_dataset(raw: bytes, policy: EvaluationPolicy) -> tuple[list, list, dict, set]:
    try:
        dataset = parse_evaluation_json(raw, "dataset")
    except EvaluationEvidenceError as exc:
        raise IsolatedEvaluationError("invalid evaluation dataset") from exc
    if not isinstance(dataset, dict) or set(dataset) != {"features", "labels", "classes", "slices"}:
        raise IsolatedEvaluationError("invalid evaluation dataset")
    features, labels, classes, slices = (
        dataset["features"], dataset["labels"], dataset["classes"], dataset["slices"]
    )
    if (
        not isinstance(features, list) or not 1 <= len(features) <= MAX_ROWS
        or not isinstance(labels, list) or len(labels) != len(features)
        or not isinstance(classes, list) or not 1 <= len(classes) <= MAX_CLASSES
        or not isinstance(slices, dict) or not 1 <= len(slices) <= MAX_SLICES
        or any(not _label(item) for item in classes)
    ):
        raise IsolatedEvaluationError("invalid evaluation dataset shape")
    allowed = set(classes)
    if len(allowed) != len(classes) or any(not _label(label) or label not in allowed for label in labels):
        raise IsolatedEvaluationError("invalid evaluation labels")

    clean_features = []
    width = None
    for row in features:
        if not isinstance(row, list) or not 1 <= len(row) <= MAX_COLUMNS:
            raise IsolatedEvaluationError("invalid evaluation features")
        if width is None:
            width = len(row)
        if len(row) != width:
            raise IsolatedEvaluationError("inconsistent feature dimensions")
        clean_row = []
        for value in row:
            if type(value) not in (int, Decimal):
                raise IsolatedEvaluationError("invalid evaluation feature")
            try:
                number = float(value)
            except (OverflowError, ValueError) as exc:
                raise IsolatedEvaluationError("invalid evaluation feature") from exc
            if not math.isfinite(number) or Decimal(str(number)) != Decimal(value):
                raise IsolatedEvaluationError("invalid evaluation feature")
            clean_row.append(number)
        clean_features.append(clean_row)

    for indices in slices.values():
        if (
            not isinstance(indices, list) or not 1 <= len(indices) <= len(features)
            or any(type(index) is not int or index < 0 or index >= len(features) for index in indices)
            or len(set(indices)) != len(indices)
        ):
            raise IsolatedEvaluationError("invalid evaluation slice")
    for requirement in policy.metrics:
        if (
            requirement.name != "accuracy"
            or requirement.direction != "minimum"
            or requirement.slice not in slices
            or len(slices[requirement.slice]) < requirement.min_samples
        ):
            raise IsolatedEvaluationError("unsupported or insufficient evaluation metric")
    return clean_features, labels, slices, allowed


def _report(labels: list, slices: dict, predictions: list, policy: EvaluationPolicy) -> bytes:
    items = []
    with localcontext() as context:
        context.prec = 40
        for requirement in policy.metrics:
            indices = slices[requirement.slice]
            correct = sum(predictions[index] == labels[index] for index in indices)
            value = (Decimal(correct) / len(indices)).quantize(Decimal("0.000000000001"), rounding=ROUND_FLOOR)
            items.append(
                '{"name":"accuracy","slice":' + json.dumps(requirement.slice)
                + ',"value":' + format(value, "f") + ',"samples":' + str(len(indices)) + "}"
            )
    return ('{"metrics":[' + ",".join(items) + "]}").encode("utf-8")


async def evaluate_classifier(
    *,
    model_bytes: bytes,
    dataset_bytes: bytes,
    artifact_sha256: str,
    policy: EvaluationPolicy,
    evaluator_image: str,
    executor: GVisorSandboxExecutor | KubernetesModelSupervisor | None = None,
) -> EvaluationResult:
    """Run numeric-feature classifier inference and score accuracy outside it.

    The policy, dataset, and image must be supplied by trusted server
    configuration. No label, slice, class list, or secret is sent to the model.
    """
    if not isinstance(policy, EvaluationPolicy):
        raise IsolatedEvaluationError("trusted evaluation policy is required")
    if not isinstance(model_bytes, bytes) or not 0 < len(model_bytes) <= MAX_MODEL_BYTES:
        raise IsolatedEvaluationError("invalid model artifact")
    if not isinstance(artifact_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", artifact_sha256):
        raise IsolatedEvaluationError("invalid artifact digest")
    if hashlib.sha256(model_bytes).hexdigest() != artifact_sha256:
        raise IsolatedEvaluationError("artifact digest mismatch")
    if not isinstance(dataset_bytes, bytes) or not 0 < len(dataset_bytes) <= MAX_REPORT_BYTES:
        raise IsolatedEvaluationError("invalid evaluation dataset size")
    if hashlib.sha256(dataset_bytes).hexdigest() != policy.dataset_sha256:
        raise IsolatedEvaluationError("dataset digest mismatch")
    validate_evaluator_image(evaluator_image, policy)
    features, labels, slices, allowed = _parse_dataset(dataset_bytes, policy)
    spec = ToolSpec(
        name="model_evaluation_inference",
        sandbox_image=evaluator_image,
        sandbox_entrypoint="services.model_sandbox_runner:predict",
        sandbox_cpu_limit=1,
        sandbox_memory_limit_mb=1024,
        sandbox_disk_limit_mb=64,
        sandbox_secret_environment={},
        max_output_bytes=1024 * 1024,
    )
    sandbox = executor if executor is not None else GVisorSandboxExecutor(max_output_bytes=1024 * 1024)
    if isinstance(sandbox, GVisorSandboxExecutor):
        if sandbox.runtime != "runsc":
            raise IsolatedEvaluationError("gVisor sandbox is required")
    elif isinstance(sandbox, KubernetesModelSupervisor):
        if sandbox.policy != policy or sandbox.evaluator_image != evaluator_image:
            raise IsolatedEvaluationError("Kubernetes supervisor policy mismatch")
    else:
        raise IsolatedEvaluationError("gVisor sandbox or Kubernetes supervisor is required")
    try:
        result = await asyncio.wait_for(
            sandbox.execute(spec, {
                "model": base64.b64encode(model_bytes).decode("ascii"),
                "features": features,
            }),
            timeout=120,
        )
    except asyncio.TimeoutError as exc:
        raise IsolatedEvaluationError("model evaluation timed out") from exc
    if (
        isinstance(result, KubernetesInferenceResult)
        and not isinstance(result.evidence, KubernetesExecutionEvidence)
    ):
        raise IsolatedEvaluationError("invalid sandbox predictions")
    if isinstance(result, KubernetesInferenceResult):
        predictions = result.predictions
        execution_evidence = result.evidence
    elif isinstance(result, dict) and set(result) == {"predictions"}:
        predictions = result["predictions"]
        execution_evidence = None
    else:
        raise IsolatedEvaluationError("invalid sandbox predictions")
    if (
        not isinstance(predictions, list)
        or len(predictions) != len(labels)
        or any(not _label(value) or value not in allowed for value in predictions)
    ):
        raise IsolatedEvaluationError("invalid sandbox predictions")
    report_bytes = _report(labels, slices, predictions, policy)
    return EvaluationResult(
        artifact_sha256=artifact_sha256,
        dataset_sha256=policy.dataset_sha256,
        policy_sha256=policy.sha256(),
        report_bytes=report_bytes,
        execution_evidence=execution_evidence,
    )
