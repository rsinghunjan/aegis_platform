"""Load a trusted, read-only model release catalog for approval evidence."""
from __future__ import annotations

import base64
import binascii
import json
import os
import re
import stat
from pathlib import Path
from typing import Any, Callable

from aegis_signing.kms_attestation import AttestationError, KMSAttestation
from services.model_approval_evidence import (
    ModelApprovalEvidenceError,
    S3ApprovalEvidenceSource,
)
from services.model_evaluation_evidence import EvaluationPolicy, MetricRequirement


_MAX_CATALOG_BYTES = 5 * 1024 * 1024
_DIGEST = re.compile(r"[0-9a-f]{64}")
_REGION = re.compile(r"[a-z]{2}(?:-gov)?-[a-z]+-[0-9]")
_KMS_KEY_ARN = re.compile(
    r"arn:aws(?:-[a-z0-9]+)*:kms:[a-z0-9-]+:\d{12}:key/[a-zA-Z0-9-]+"
)
_CATALOG_KEYS = {"schema_version", "aws_region", "releases"}
_RELEASE_KEYS = {
    "tenant_id", "model_name", "artifact_sha256", "evaluation_sha256",
    "artifact", "evaluation_envelope", "evaluation_report_base64", "policy",
}
_ARTIFACT_KEYS = {
    "bucket", "key", "version_id", "expected_bucket_owner", "max_bytes",
}
_POLICY_KEYS = {
    "tenant_id", "model_name", "dataset_sha256", "evaluator_image_sha256",
    "signing_key_arn", "kubernetes_namespace", "kubernetes_runtime_class",
    "max_age_seconds", "metrics",
}
_METRIC_KEYS = {"name", "slice", "direction", "threshold", "min_samples"}


class ModelReleaseCatalogError(ValueError):
    """Raised when trusted model release configuration is invalid."""


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ModelReleaseCatalogError("duplicate catalog JSON field")
        result[key] = value
    return result


def _keys(value: Any, expected: set[str], context: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != expected:
        raise ModelReleaseCatalogError(f"invalid {context} fields")
    return value


def _policy(raw: Any) -> EvaluationPolicy:
    config = _keys(raw, _POLICY_KEYS, "evaluation policy")
    metrics = config["metrics"]
    if not isinstance(metrics, list) or not metrics:
        raise ModelReleaseCatalogError("evaluation policy metrics are required")
    try:
        requirements = tuple(
            MetricRequirement(**_keys(metric, _METRIC_KEYS, "metric requirement"))
            for metric in metrics
        )
        return EvaluationPolicy(
            **{key: config[key] for key in _POLICY_KEYS - {"metrics"}},
            metrics=requirements,
        )
    except (TypeError, ValueError) as exc:
        raise ModelReleaseCatalogError("invalid evaluation policy") from exc


class ModelReleaseCatalog:
    """Resolve request digests only to exact, operator-configured release evidence."""

    def __init__(
        self,
        catalog: dict[str, Any],
        *,
        client_factory: Callable[..., Any],
    ):
        config = _keys(catalog, _CATALOG_KEYS, "catalog")
        region = config["aws_region"]
        releases = config["releases"]
        if (
            type(config["schema_version"]) is not int or config["schema_version"] != 1
            or not isinstance(region, str) or not _REGION.fullmatch(region)
            or not isinstance(releases, list) or len(releases) > 1000
        ):
            raise ModelReleaseCatalogError("invalid release catalog")
        self._s3 = client_factory("s3", region_name=region)
        self._client_factory = client_factory
        self._verifiers: dict[str, KMSAttestation] = {}
        self._releases: dict[tuple[str, str, str, str], S3ApprovalEvidenceSource] = {}
        self._policies: dict[tuple[str, str], EvaluationPolicy] = {}
        for raw in releases:
            self._add_release(raw, region)

    def _add_release(self, raw: Any, region: str) -> None:
        release = _keys(raw, _RELEASE_KEYS, "release")
        tenant_id, model_name = release["tenant_id"], release["model_name"]
        artifact_sha256, evaluation_sha256 = (
            release["artifact_sha256"], release["evaluation_sha256"],
        )
        artifact = _keys(release["artifact"], _ARTIFACT_KEYS, "artifact locator")
        report_encoded = release["evaluation_report_base64"]
        if (
            not isinstance(tenant_id, str) or not tenant_id.strip() or len(tenant_id) > 128
            or not isinstance(model_name, str) or not model_name.strip() or len(model_name) > 128
            or not isinstance(artifact_sha256, str) or not _DIGEST.fullmatch(artifact_sha256)
            or not isinstance(evaluation_sha256, str) or not _DIGEST.fullmatch(evaluation_sha256)
            or not isinstance(report_encoded, str)
        ):
            raise ModelReleaseCatalogError("invalid release identity or digest")
        policy = _policy(release["policy"])
        if policy.tenant_id != tenant_id or policy.model_name != model_name:
            raise ModelReleaseCatalogError("release identity does not match evaluation policy")
        previous_policy = self._policies.get((tenant_id, model_name))
        if previous_policy is not None and previous_policy != policy:
            raise ModelReleaseCatalogError("conflicting current policies for tenant and model")
        if (
            not isinstance(artifact["bucket"], str) or not artifact["bucket"].strip()
            or artifact["bucket"] != artifact["bucket"].strip()
            or not isinstance(artifact["key"], str) or not artifact["key"]
            or len(artifact["key"].encode("utf-8")) > 1024
            or not isinstance(artifact["version_id"], str)
            or not artifact["version_id"] or artifact["version_id"] == "null"
            or artifact["version_id"] != artifact["version_id"].strip()
            or len(artifact["version_id"].encode("utf-8")) > 1024
            or not isinstance(artifact["expected_bucket_owner"], str)
            or not re.fullmatch(r"[0-9]{12}", artifact["expected_bucket_owner"])
            or type(artifact["max_bytes"]) is not int or artifact["max_bytes"] < 1
        ):
            raise ModelReleaseCatalogError("invalid exact S3 artifact locator")
        if not isinstance(release["evaluation_envelope"], dict):
            raise ModelReleaseCatalogError("evaluation envelope must be a JSON object")
        try:
            report_bytes = base64.b64decode(report_encoded, validate=True)
        except (ValueError, binascii.Error) as exc:
            raise ModelReleaseCatalogError("evaluation report must be valid base64") from exc
        if not 0 < len(report_bytes) <= 1024 * 1024:
            raise ModelReleaseCatalogError("evaluation report size is invalid")
        key_arn = policy.signing_key_arn
        verifier = self._verifiers.get(key_arn)
        if verifier is None:
            if not _KMS_KEY_ARN.fullmatch(key_arn):
                raise ModelReleaseCatalogError("invalid KMS verification key")
            key_region = key_arn.split(":")[3]
            try:
                verifier = KMSAttestation(
                    self._client_factory("kms", region_name=key_region), key_arn,
                )
            except AttestationError as exc:
                raise ModelReleaseCatalogError("invalid KMS verification key") from exc
            self._verifiers[key_arn] = verifier
        source = S3ApprovalEvidenceSource(
            client=self._s3,
            bucket=artifact["bucket"],
            key=artifact["key"],
            version_id=artifact["version_id"],
            expected_bucket_owner=artifact["expected_bucket_owner"],
            artifact_sha256=artifact_sha256,
            max_bytes=artifact["max_bytes"],
            envelope=release["evaluation_envelope"],
            report_bytes=report_bytes,
            policy=policy,
            verifier=verifier,
        )
        identity = (tenant_id, model_name, artifact_sha256, evaluation_sha256)
        if identity in self._releases:
            raise ModelReleaseCatalogError("duplicate release selector")
        self._releases[identity] = source
        self._policies[(tenant_id, model_name)] = policy

    def __call__(
        self, tenant_id: str, model_name: str,
        artifact_sha256: str, evaluation_sha256: str,
    ) -> S3ApprovalEvidenceSource:
        try:
            return self._releases[
                (tenant_id, model_name, artifact_sha256, evaluation_sha256)
            ]
        except KeyError as exc:
            raise ModelApprovalEvidenceError(
                "requested model release is not registered"
            ) from exc


def model_release_catalog_from_environment(
    *,
    client_factory: Callable[..., Any] | None = None,
) -> ModelReleaseCatalog | None:
    """Load the catalog named by AEGIS_MODEL_RELEASE_CATALOG, if configured."""
    catalog_path = os.getenv("AEGIS_MODEL_RELEASE_CATALOG", "").strip()
    if not catalog_path:
        return None
    try:
        path = Path(catalog_path)
        metadata = path.stat()
        if (
            path.is_symlink() or not stat.S_ISREG(metadata.st_mode)
            or metadata.st_size > _MAX_CATALOG_BYTES
        ):
            raise ModelReleaseCatalogError("release catalog file is not a bounded regular file")
        raw = path.read_bytes()
        parsed = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_object)
    except ModelReleaseCatalogError:
        raise
    except (OSError, UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise ModelReleaseCatalogError("could not load trusted model release catalog") from exc
    if not isinstance(parsed, dict):
        raise ModelReleaseCatalogError("release catalog must be a JSON object")
    if client_factory is None:
        try:
            import boto3
        except ImportError as exc:
            raise ModelReleaseCatalogError("boto3 is required for model approval evidence") from exc
        client_factory = boto3.client
    return ModelReleaseCatalog(parsed, client_factory=client_factory)
