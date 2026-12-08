"""Verify evaluation evidence against model approval records, without deploying."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import select

from aegis_signing.kms_attestation import KMSAttestation
from services.model_approvals import ModelApprovalRow, ModelApprovalStore, _review_hash
from services.model_evaluation_evidence import (
    EvaluationClaims,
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
    return validate_evaluation_claims(
        envelope, report_bytes,
        artifact_sha256=hashlib.sha256(artifact_bytes).hexdigest(),
        policy=policy, verifier=verifier, now=_now(),
    )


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
