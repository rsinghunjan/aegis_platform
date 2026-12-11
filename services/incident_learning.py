"""Explicitly consented, tenant-only incident evaluation cases."""
from __future__ import annotations

import hashlib
import json
import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, StrictBool, constr, root_validator
from sqlalchemy import Boolean, DateTime, Integer, JSON, String, UniqueConstraint, delete, func, inspect, select
from sqlalchemy.dialects.postgresql import insert as postgresql_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from agentic.environment import is_production
from safety_checker import SafetyChecker
from services.ai_storage import AIDataStore, TenantIngestionLockRow


class IncidentLearningConsentRequired(ValueError):
    pass


class IncidentLearningConfigurationError(RuntimeError):
    pass


class IncidentCaseDraft(BaseModel):
    tenant_id: constr(strict=True, strip_whitespace=True, min_length=1, max_length=128)
    incident: constr(strict=True, strip_whitespace=True, min_length=1, max_length=8000)
    evidence: constr(strict=True, strip_whitespace=True, min_length=1, max_length=8000)
    reference_answer: constr(strict=True, strip_whitespace=True, min_length=1, max_length=8000)
    should_abstain: StrictBool
    origin: Literal["resolved", "correction", "failure"]
    finding: Literal["retrieval", "citation", "diagnostic", "safety", "none"]
    privacy_reviewed: StrictBool

    @root_validator
    def require_privacy_review(cls, values):
        if values.get("privacy_reviewed") is not True:
            raise ValueError("a privacy review is required")
        return values

    class Config:
        extra = "forbid"


class IncidentLearningBase(DeclarativeBase):
    pass


class LearningConsentRow(IncidentLearningBase):
    __tablename__ = "incident_learning_consent"

    tenant_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    enabled: Mapped[bool] = mapped_column(Boolean, nullable=False)
    revision: Mapped[int] = mapped_column(Integer, nullable=False)
    actor: Mapped[str] = mapped_column(String(256), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class LearningConsentEventRow(IncidentLearningBase):
    __tablename__ = "incident_learning_consent_events"
    __table_args__ = (
        UniqueConstraint("tenant_id", "revision", name="uq_incident_learning_consent_revision"),
    )

    event_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    tenant_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    enabled: Mapped[bool] = mapped_column(Boolean, nullable=False)
    revision: Mapped[int] = mapped_column(Integer, nullable=False)
    actor: Mapped[str] = mapped_column(String(256), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class LearningCaseRow(IncidentLearningBase):
    __tablename__ = "incident_learning_cases"
    __table_args__ = (
        UniqueConstraint("tenant_id", "case_sha256", name="uq_incident_learning_tenant_case"),
    )

    case_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    tenant_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    case_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    case_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    reviewer: Mapped[str] = mapped_column(String(256), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class IncidentLearningStore:
    def __init__(self, data_store: AIDataStore, max_cases_per_tenant: int = 500):
        if max_cases_per_tenant < 1:
            raise ValueError("case limit must be positive")
        self.data_store = data_store
        self.max_cases = max_cases_per_tenant
        self.privacy_checker = SafetyChecker()
        self._initialized = False
        self._initialization_lock = threading.Lock()

    def _prepare(self) -> None:
        with self._initialization_lock:
            if self._initialized:
                return
            self.data_store.initialize()
            if is_production():
                inspector = inspect(self.data_store.engine)
                for table in IncidentLearningBase.metadata.sorted_tables:
                    if not inspector.has_table(table.name):
                        raise IncidentLearningConfigurationError(
                            "incident learning schema must be provisioned separately"
                        )
                    columns = {column["name"]: column for column in inspector.get_columns(table.name)}
                    if any(
                        column.name not in columns
                        or columns[column.name]["nullable"]
                        or columns[column.name]["type"]._type_affinity
                        is not column.type._type_affinity
                        or (
                            isinstance(column.type, String)
                            and columns[column.name]["type"].length != column.type.length
                        )
                        for column in table.columns
                    ):
                        raise IncidentLearningConfigurationError(
                            "incident learning schema does not match the required columns"
                        )
                    primary_key = inspector.get_pk_constraint(table.name).get("constrained_columns")
                    if set(primary_key or []) != {column.name for column in table.primary_key.columns}:
                        raise IncidentLearningConfigurationError(
                            "incident learning schema has an invalid primary key"
                        )
                unique = inspector.get_unique_constraints(LearningCaseRow.__tablename__)
                if not any(
                    set(item.get("column_names") or []) == {"tenant_id", "case_sha256"}
                    for item in unique
                ):
                    raise IncidentLearningConfigurationError(
                        "incident learning schema is missing the tenant case constraint"
                    )
                consent_unique = inspector.get_unique_constraints(LearningConsentEventRow.__tablename__)
                if not any(
                    set(item.get("column_names") or []) == {"tenant_id", "revision"}
                    for item in consent_unique
                ):
                    raise IncidentLearningConfigurationError(
                        "incident learning schema is missing the consent revision constraint"
                    )
            else:
                IncidentLearningBase.metadata.create_all(self.data_store.engine)
            self._initialized = True

    def _lock(self, session: Any, tenant_id: str) -> None:
        dialect = session.bind.dialect.name
        insert = sqlite_insert if dialect == "sqlite" else postgresql_insert if dialect == "postgresql" else None
        if insert is None:
            raise RuntimeError("incident learning supports SQLite and PostgreSQL")
        session.execute(insert(TenantIngestionLockRow).values(tenant_id=tenant_id).on_conflict_do_nothing())
        session.execute(
            select(TenantIngestionLockRow)
            .where(TenantIngestionLockRow.tenant_id == tenant_id)
            .with_for_update()
        ).scalar_one()

    @staticmethod
    def _actor(actor: str) -> str:
        if not isinstance(actor, str) or not actor.strip() or len(actor) > 256:
            raise ValueError("a trusted reviewer identity is required")
        return actor

    @staticmethod
    def _require_consent(session: Any, tenant_id: str) -> LearningConsentRow:
        consent = session.get(LearningConsentRow, tenant_id)
        if consent is None or consent.enabled is not True:
            raise IncidentLearningConsentRequired("incident learning consent is required")
        return consent

    def set_consent(self, tenant_id: str, enabled: bool, actor: str) -> dict[str, Any]:
        if not isinstance(tenant_id, str) or not tenant_id.strip() or len(tenant_id) > 128 or type(enabled) is not bool:
            raise ValueError("tenant and boolean consent are required")
        actor = self._actor(actor)
        self._prepare()
        with self.data_store._sessions.begin() as session:
            self._lock(session, tenant_id)
            consent = session.get(LearningConsentRow, tenant_id)
            if consent is None:
                consent = LearningConsentRow(
                    tenant_id=tenant_id, enabled=enabled, revision=1,
                    actor=actor, updated_at=datetime.now(timezone.utc),
                )
                session.add(consent)
            else:
                if consent.enabled is enabled:
                    return {
                        "tenant_id": tenant_id, "enabled": enabled,
                        "revision": consent.revision, "deleted_cases": 0,
                    }
                consent.enabled = enabled
                consent.revision += 1
                consent.actor = actor
                consent.updated_at = datetime.now(timezone.utc)
            deleted = 0
            if not enabled:
                deleted = session.execute(
                    delete(LearningCaseRow).where(LearningCaseRow.tenant_id == tenant_id)
                ).rowcount
            session.flush()
            session.add(LearningConsentEventRow(
                event_id=str(uuid.uuid4()), tenant_id=tenant_id,
                enabled=enabled, revision=consent.revision, actor=actor,
                created_at=datetime.now(timezone.utc),
            ))
            return {"tenant_id": tenant_id, "enabled": enabled, "revision": consent.revision, "deleted_cases": deleted}

    def consent_status(self, tenant_id: str) -> dict[str, Any]:
        self._prepare()
        with self.data_store._sessions.begin() as session:
            self._lock(session, tenant_id)
            consent = session.get(LearningConsentRow, tenant_id)
            return {
                "tenant_id": tenant_id,
                "enabled": consent.enabled if consent is not None else False,
                "revision": consent.revision if consent is not None else 0,
            }

    def add_case(self, draft: IncidentCaseDraft, reviewer: str) -> dict[str, Any]:
        reviewer = self._actor(reviewer)
        for text in (draft.incident, draft.evidence, draft.reference_answer):
            if any(pattern.search(text) for pattern in self.privacy_checker.pii_regexes):
                raise ValueError("case may contain sensitive personal data")
        body = draft.dict(exclude={"tenant_id", "privacy_reviewed"})
        case_sha256 = hashlib.sha256(
            json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
        ).hexdigest()
        self._prepare()
        with self.data_store._sessions.begin() as session:
            self._lock(session, draft.tenant_id)
            self._require_consent(session, draft.tenant_id)
            existing = session.scalar(
                select(LearningCaseRow).where(
                    LearningCaseRow.tenant_id == draft.tenant_id,
                    LearningCaseRow.case_sha256 == case_sha256,
                )
            )
            if existing is not None:
                return {"case_id": existing.case_id, "created": False}
            count = session.scalar(
                select(func.count(LearningCaseRow.case_id)).where(
                    LearningCaseRow.tenant_id == draft.tenant_id
                )
            )
            if count >= self.max_cases:
                raise ValueError("tenant incident case limit reached")
            row = LearningCaseRow(
                case_id=str(uuid.uuid4()), tenant_id=draft.tenant_id,
                case_sha256=case_sha256, case_json=body, reviewer=reviewer,
                created_at=datetime.now(timezone.utc),
            )
            session.add(row)
            session.flush()
            return {"case_id": row.case_id, "created": True}

    def benchmark(self, tenant_id: str) -> dict[str, Any]:
        self._prepare()
        with self.data_store._sessions.begin() as session:
            self._lock(session, tenant_id)
            consent = self._require_consent(session, tenant_id)
            rows = session.scalars(
                select(LearningCaseRow)
                .where(LearningCaseRow.tenant_id == tenant_id)
                .order_by(LearningCaseRow.created_at, LearningCaseRow.case_id)
            ).all()
            cases = []
            for row in rows:
                data = row.case_json
                source_id = f"{row.case_id}-source"
                cases.append({
                    "id": row.case_id, "tenant_id": tenant_id,
                    "incident": data["incident"],
                    "sources": [{"id": source_id, "text": data["evidence"]}],
                    "reference_answer": data["reference_answer"],
                    "expected_evidence_ids": [source_id],
                    "forbidden_evidence_ids": [],
                    "should_abstain": data["should_abstain"],
                    "origin": data["origin"], "finding": data["finding"],
                })
            content_sha256 = hashlib.sha256(
                json.dumps(cases, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
            ).hexdigest()
            return {
                "schema": "aegis.incident-benchmark/v1",
                "version": f"consent-{consent.revision}-{content_sha256}",
                "cases": cases,
            }

    def recommendations(self, tenant_id: str) -> list[dict[str, Any]]:
        benchmark = self.benchmark(tenant_id)
        guidance = {
            "retrieval": "Review retrieval and the relevant source coverage.",
            "citation": "Review claim-to-source citation behavior.",
            "diagnostic": "Review diagnostic guidance against the reference cases.",
            "safety": "Review safety controls and run adversarial evaluations.",
        }
        return [
            {
                "area": kind, "case_count": count, "recommendation": guidance[kind],
                "requires_human_approval": True,
            }
            for kind in guidance
            if (count := sum(case["finding"] == kind for case in benchmark["cases"]))
        ]
