"""Verify evaluation evidence against model approval records, without deploying."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from botocore.exceptions import BotoCoreError
from sqlalchemy import select

from aegis_signing.kms_attestation import AttestationError, KMSAttestation
from services.s3_model_artifacts import S3ArtifactError, read_verified_model_version
from services.model_approvals import ModelApprovalRow, ModelApprovalStore, _review_hash
from services.model_evaluation_evidence import (
    EvaluationClaims,
    EvaluationEvidenceError,
    EvaluationPolicy,
    validate_evaluation_claims,
)


APPROVAL_VALIDITY = timedelta(hours=24)


class ModelApprovalEvidenceError(ValueError):
    pass


@dataclass(frozen=True)
class CheckedModelApproval:
    approval_id: str
    claims: EvaluationClaims
    decided_by: str
    expires_at: datetime


@dataclass(frozen=True)
class S3ApprovalEvidenceSource:
    client: Any
    bucket: str
    key: str
    version_id: str
    expected_bucket_owner: str
    artifact_sha256: str
    max_bytes: int
    envelope: Any
    report_bytes: bytes
    policy: EvaluationPolicy
    verifier: KMSAttestation


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _verify(
    artifact_bytes: bytes,
    envelope: Any,
    report_bytes: bytes,
    policy: EvaluationPolicy,
    verifier: KMSAttestation,
) -> EvaluationClaims:
    if not isinstance(artifact_bytes, bytes) or not artifact_bytes:
        raise ModelApprovalEvidenceError("actual artifact bytes are required")
    try:
        return validate_evaluation_claims(
            envelope, report_bytes,
            artifact_sha256=hashlib.sha256(artifact_bytes).hexdigest(),
            policy=policy, verifier=verifier, now=_now(),
        )
    except (AttestationError, EvaluationEvidenceError) as exc:
        raise ModelApprovalEvidenceError("signed evaluation evidence is invalid") from exc


def _require_current(claims: EvaluationClaims, policy: EvaluationPolicy, now: datetime) -> None:
    if now < claims.completed_at or now - claims.completed_at > timedelta(seconds=policy.max_age_seconds):
        raise ModelApprovalEvidenceError("evaluation is not current")


def request_evidence_bound_approval(
    store: ModelApprovalStore,
    *,
    artifact_bytes: bytes,
    envelope: Any,
    report_bytes: bytes,
    policy: EvaluationPolicy,
    verifier: KMSAttestation,
    requested_by: str,
) -> tuple[dict, EvaluationClaims]:
    """Create a review record from verified bytes and claims, not caller digests.

    The caller must authorize the requester and select the current policy and
    verifier from trusted configuration. Verification is point-in-time.
    """
    claims = _verify(artifact_bytes, envelope, report_bytes, policy, verifier)
    _require_current(claims, policy, _now())
    approval = store.create(
        claims.tenant_id, claims.model_name, claims.artifact_sha256,
        claims.statement_sha256, requested_by,
    )
    return approval, claims


def request_s3_evidence_bound_approval(
    store: ModelApprovalStore,
    *,
    source: S3ApprovalEvidenceSource,
    tenant_id: str,
    model_name: str,
    artifact_sha256: str,
    evaluation_sha256: str,
    requested_by: str,
) -> tuple[dict, EvaluationClaims]:
    """Fetch one trusted S3 version and create approval from independently verified evidence."""
    if (
        not isinstance(source, S3ApprovalEvidenceSource)
        or not isinstance(source.policy, EvaluationPolicy)
        or not isinstance(source.verifier, KMSAttestation)
        or source.policy.tenant_id != tenant_id
        or source.policy.model_name != model_name
    ):
        raise ModelApprovalEvidenceError("trusted artifact and evaluation configuration is unavailable")
    try:
        artifact = read_verified_model_version(
            source.client, bucket=source.bucket, key=source.key,
            version_id=source.version_id,
            expected_bucket_owner=source.expected_bucket_owner,
            expected_sha256=source.artifact_sha256,
            max_bytes=source.max_bytes,
        )
    except (S3ArtifactError, BotoCoreError) as exc:
        raise ModelApprovalEvidenceError("trusted S3 artifact verification failed") from exc
    claims = _verify(
        artifact.content, source.envelope, source.report_bytes,
        source.policy, source.verifier,
    )
    if (
        artifact.version_id != source.version_id
        or claims.tenant_id != tenant_id or claims.model_name != model_name
        or claims.artifact_sha256 != artifact_sha256
        or claims.statement_sha256 != evaluation_sha256
    ):
        raise ModelApprovalEvidenceError("requested digests do not match verified evidence")
    _require_current(claims, source.policy, _now())
    approval = store.create(
        claims.tenant_id, claims.model_name, claims.artifact_sha256,
        claims.statement_sha256, requested_by, evaluation_verified=True,
        artifact_s3_bucket=artifact.bucket,
        artifact_s3_key=artifact.key,
        artifact_s3_version_id=artifact.version_id,
        evaluation_envelope_json=json.dumps(
            source.envelope, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        ),
        evaluation_report=source.report_bytes.decode("utf-8"),
    )
    return approval, claims


def verify_pending_s3_approval(
    store: ModelApprovalStore,
    *,
    source: S3ApprovalEvidenceSource,
    tenant_id: str,
    approval_id: str,
) -> EvaluationClaims:
    """Re-fetch and verify exact pending approval evidence before a human approves."""
    record = store.get(tenant_id, approval_id)
    if (
        record is None or record["status"] != "pending"
        or record["evaluation_verified"] is not True
        or not isinstance(source, S3ApprovalEvidenceSource)
        or source.policy.tenant_id != tenant_id
        or source.policy.model_name != record["model_name"]
        or source.artifact_sha256 != record["artifact_sha256"]
        or source.bucket != record["artifact_s3_bucket"]
        or source.key != record["artifact_s3_key"]
        or source.version_id != record["artifact_s3_version_id"]
    ):
        raise ModelApprovalEvidenceError("pending approval does not match trusted artifact evidence")
    try:
        artifact = read_verified_model_version(
            source.client, bucket=source.bucket, key=source.key,
            version_id=source.version_id,
            expected_bucket_owner=source.expected_bucket_owner,
            expected_sha256=source.artifact_sha256,
            max_bytes=source.max_bytes,
        )
    except (S3ArtifactError, BotoCoreError) as exc:
        raise ModelApprovalEvidenceError("trusted S3 artifact verification failed") from exc
    claims = _verify(
        artifact.content, source.envelope, source.report_bytes,
        source.policy, source.verifier,
    )
    if (
        claims.tenant_id != tenant_id
        or claims.model_name != record["model_name"]
        or claims.artifact_sha256 != record["artifact_sha256"]
        or claims.statement_sha256 != record["evaluation_sha256"]
    ):
        raise ModelApprovalEvidenceError("pending approval evidence has changed")
    _require_current(claims, source.policy, _now())
    return claims


def check_approved_evidence(
    store: ModelApprovalStore,
    *,
    tenant_id: str,
    approval_id: str,
    artifact_bytes: bytes,
    envelope: Any,
    report_bytes: bytes,
    policy: EvaluationPolicy,
    verifier: KMSAttestation,
) -> CheckedModelApproval:
    """Check current evidence and a matching, unexpired human decision.

    This is a point-in-time check, not an authorization or reservation for
    deployment. The caller must independently authorize the tenant and load
    current policy and verification keys from trusted configuration.
    """
    if not isinstance(policy, EvaluationPolicy) or tenant_id != policy.tenant_id:
        raise ModelApprovalEvidenceError("approval tenant does not match trusted policy")
    claims = _verify(artifact_bytes, envelope, report_bytes, policy, verifier)
    with store.store.sessions() as session:
        row = session.scalar(select(ModelApprovalRow).where(
            ModelApprovalRow.tenant_id == tenant_id,
            ModelApprovalRow.approval_id == approval_id,
        ))
        if row is None:
            raise ModelApprovalEvidenceError("model approval not found")
        expected_review = _review_hash(
            row.approval_id, row.tenant_id, row.model_name, row.artifact_sha256,
            row.evaluation_sha256, row.requested_by,
        )
        if (
            row.status != "approved" or row.review_sha256 != expected_review
            or row.model_name != claims.model_name
            or row.artifact_sha256 != claims.artifact_sha256
            or row.evaluation_sha256 != claims.statement_sha256
            or not isinstance(row.decided_by, str) or not row.decided_by.strip()
            or not isinstance(row.created_at, datetime)
            or not isinstance(row.decided_at, datetime)
            or row.created_at.tzinfo is not None or row.decided_at.tzinfo is not None
        ):
            raise ModelApprovalEvidenceError("approval does not match verified evidence")
        created = row.created_at.replace(tzinfo=timezone.utc)
        decided = row.decided_at.replace(tzinfo=timezone.utc)
        now = _now()
        expires = decided + APPROVAL_VALIDITY
        _require_current(claims, policy, now)
        if claims.completed_at > created or created > decided or decided > now or now >= expires:
            raise ModelApprovalEvidenceError("approval is not current")
        return CheckedModelApproval(
            approval_id=row.approval_id, claims=claims,
            decided_by=row.decided_by, expires_at=expires,
        )


def check_s3_approved_evidence(
    store: ModelApprovalStore,
    *,
    source: S3ApprovalEvidenceSource,
    tenant_id: str,
    approval_id: str,
) -> CheckedModelApproval:
    """Re-fetch the recorded exact S3 version and verify an approved decision."""
    record = store.get(tenant_id, approval_id)
    if (
        record is None or record["evaluation_verified"] is not True
        or not isinstance(source, S3ApprovalEvidenceSource)
        or source.policy.tenant_id != tenant_id
        or source.policy.model_name != record["model_name"]
        or source.artifact_sha256 != record["artifact_sha256"]
        or source.bucket != record["artifact_s3_bucket"]
        or source.key != record["artifact_s3_key"]
        or source.version_id != record["artifact_s3_version_id"]
    ):
        raise ModelApprovalEvidenceError("approval does not match trusted artifact evidence")
    try:
        artifact = read_verified_model_version(
            source.client, bucket=source.bucket, key=source.key,
            version_id=source.version_id,
            expected_bucket_owner=source.expected_bucket_owner,
            expected_sha256=source.artifact_sha256,
            max_bytes=source.max_bytes,
        )
    except (S3ArtifactError, BotoCoreError) as exc:
        raise ModelApprovalEvidenceError("trusted S3 artifact verification failed") from exc
    return check_approved_evidence(
        store, tenant_id=tenant_id, approval_id=approval_id,
        artifact_bytes=artifact.content, envelope=source.envelope,
        report_bytes=source.report_bytes, policy=source.policy,
        verifier=source.verifier,
    )
