"""Records model approval decisions; these records do not authorize deployment."""
from __future__ import annotations

import hashlib
import json
import re
import uuid
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import Boolean, DateTime, String, Text, select, update
from sqlalchemy.orm import Mapped, mapped_column

from agentic.runtime import AgentBase, AgentStore


class ModelApprovalRow(AgentBase):
    __tablename__ = "model_approvals"

    approval_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    tenant_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    model_name: Mapped[str] = mapped_column(String(128), nullable=False)
    artifact_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    evaluation_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    requested_by: Mapped[str] = mapped_column(String(255), nullable=False)
    review_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False)
    evaluation_verified: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    artifact_s3_bucket: Mapped[Optional[str]] = mapped_column(String(255))
    artifact_s3_key: Mapped[Optional[str]] = mapped_column(Text)
    artifact_s3_version_id: Mapped[Optional[str]] = mapped_column(String(1024))
    evaluation_envelope_json: Mapped[Optional[str]] = mapped_column(Text)
    evaluation_report: Mapped[Optional[str]] = mapped_column(Text)
    decided_by: Mapped[Optional[str]] = mapped_column(String(255))
    reason: Mapped[Optional[str]] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    decided_at: Mapped[Optional[datetime]] = mapped_column(DateTime)


class ModelApprovalConflict(ValueError):
    pass


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _review_hash(
    approval_id: str, tenant_id: str, model_name: str,
    artifact_sha256: str, evaluation_sha256: str, requested_by: str,
) -> str:
    content = {
        "version": 1,
        "approval_id": approval_id,
        "tenant_id": tenant_id,
        "model_name": model_name,
        "artifact_sha256": artifact_sha256,
        "evaluation_sha256": evaluation_sha256,
        "requested_by": requested_by,
    }
    return hashlib.sha256(
        json.dumps(content, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def _as_dict(row: ModelApprovalRow, *, include_evidence: bool = False) -> dict:
    result = {
        "approval_id": row.approval_id,
        "tenant_id": row.tenant_id,
        "model_name": row.model_name,
        "artifact_sha256": row.artifact_sha256,
        "evaluation_sha256": row.evaluation_sha256,
        "requested_by": row.requested_by,
        "review_sha256": row.review_sha256,
        "status": row.status,
        "decided_by": row.decided_by,
        "reason": row.reason,
        "created_at": row.created_at.isoformat() + "Z",
        "decided_at": row.decided_at.isoformat() + "Z" if row.decided_at else None,
        "evaluation_verified": row.evaluation_verified,
        "authorizes_deployment": False,
    }
    if include_evidence:
        result.update({
            "artifact_s3_bucket": row.artifact_s3_bucket,
            "artifact_s3_key": row.artifact_s3_key,
            "artifact_s3_version_id": row.artifact_s3_version_id,
            "evaluation_envelope": json.loads(row.evaluation_envelope_json)
            if row.evaluation_envelope_json else None,
            "evaluation_report": row.evaluation_report,
        })
    return result


class ModelApprovalStore:
    def __init__(self, store: AgentStore):
        self.store = store

    def create(
        self, tenant_id: str, model_name: str, artifact_sha256: str,
        evaluation_sha256: str, requested_by: str, *, evaluation_verified: bool = False,
        artifact_s3_bucket: Optional[str] = None, artifact_s3_key: Optional[str] = None,
        artifact_s3_version_id: Optional[str] = None,
        evaluation_envelope_json: Optional[str] = None,
        evaluation_report: Optional[str] = None,
    ) -> dict:
        if (
            not tenant_id or tenant_id != tenant_id.strip() or len(tenant_id) > 128
            or not model_name or model_name != model_name.strip() or len(model_name) > 128
            or not requested_by.strip() or len(requested_by) > 255
            or type(evaluation_verified) is not bool
            or any(value is not None and not isinstance(value, str) for value in (
                artifact_s3_bucket, artifact_s3_key, artifact_s3_version_id,
                evaluation_envelope_json, evaluation_report,
            ))
            or (evaluation_verified and not all((
                artifact_s3_bucket, artifact_s3_key, artifact_s3_version_id,
                evaluation_envelope_json, evaluation_report,
            )))
            or not re.fullmatch(r"[0-9a-f]{64}", artifact_sha256)
            or not re.fullmatch(r"[0-9a-f]{64}", evaluation_sha256)
        ):
            raise ValueError("invalid model approval request")
        approval_id = str(uuid.uuid4())
        row = ModelApprovalRow(
            approval_id=approval_id, tenant_id=tenant_id, model_name=model_name,
            artifact_sha256=artifact_sha256, evaluation_sha256=evaluation_sha256,
            requested_by=requested_by,
            review_sha256=_review_hash(
                approval_id, tenant_id, model_name, artifact_sha256,
                evaluation_sha256, requested_by,
            ),
            status="pending", created_at=_now(),
            evaluation_verified=evaluation_verified,
            artifact_s3_bucket=artifact_s3_bucket,
            artifact_s3_key=artifact_s3_key,
            artifact_s3_version_id=artifact_s3_version_id,
            evaluation_envelope_json=evaluation_envelope_json,
            evaluation_report=evaluation_report,
        )
        with self.store.sessions() as session:
            session.add(row)
            session.commit()
            return _as_dict(row)

    def get(self, tenant_id: str, approval_id: str) -> Optional[dict]:
        with self.store.sessions() as session:
            row = session.scalar(select(ModelApprovalRow).where(
                ModelApprovalRow.tenant_id == tenant_id,
                ModelApprovalRow.approval_id == approval_id,
            ))
            return _as_dict(row, include_evidence=True) if row is not None else None

    def list_pending(self, tenant_id: str, limit: int, offset: int) -> list[dict]:
        with self.store.sessions() as session:
            rows = session.scalars(
                select(ModelApprovalRow).where(
                    ModelApprovalRow.tenant_id == tenant_id,
                    ModelApprovalRow.status == "pending",
                ).order_by(ModelApprovalRow.created_at, ModelApprovalRow.approval_id)
                .limit(limit).offset(offset)
            ).all()
            return [_as_dict(row) for row in rows]

    def decide(
        self, tenant_id: str, approval_id: str, review_sha256: str,
        actor: str, decision: str, reason: str,
    ) -> dict:
        if decision not in ("approve", "deny") or not actor.strip():
            raise ValueError("valid decision and actor are required")
        if decision == "deny" and not reason.strip():
            raise ValueError("denial reason is required")
        with self.store.sessions() as session:
            row = session.scalar(select(ModelApprovalRow).where(
                ModelApprovalRow.tenant_id == tenant_id,
                ModelApprovalRow.approval_id == approval_id,
            ))
            if row is None:
                raise LookupError("model approval not found")
            expected_hash = _review_hash(
                row.approval_id, row.tenant_id, row.model_name, row.artifact_sha256,
                row.evaluation_sha256, row.requested_by,
            )
            if row.status != "pending" or row.review_sha256 != expected_hash or review_sha256 != expected_hash:
                raise ModelApprovalConflict("approval is not pending or review has changed")
            result = session.execute(
                update(ModelApprovalRow).where(
                    ModelApprovalRow.tenant_id == tenant_id,
                    ModelApprovalRow.approval_id == approval_id,
                    ModelApprovalRow.status == "pending",
                    ModelApprovalRow.review_sha256 == review_sha256,
                    ModelApprovalRow.model_name == row.model_name,
                    ModelApprovalRow.artifact_sha256 == row.artifact_sha256,
                    ModelApprovalRow.evaluation_sha256 == row.evaluation_sha256,
                    ModelApprovalRow.requested_by == row.requested_by,
                ).values(
                    status="approved" if decision == "approve" else "denied",
                    decided_by=actor, reason=reason, decided_at=_now(),
                )
            )
            if result.rowcount != 1:
                raise ModelApprovalConflict("approval is not pending or review has changed")
            session.commit()
            row = session.get(ModelApprovalRow, approval_id)
            return _as_dict(row)
