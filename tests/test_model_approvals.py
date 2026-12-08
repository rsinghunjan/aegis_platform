from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from dataclasses import replace
from pathlib import Path
from threading import Barrier
from datetime import datetime, timezone

import pytest
from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, inspect, text, update

from aegis_db.migrations import verify_database_schema
from agentic.runtime import AgentRuntime, AgentStore
from agentic.worker import AgentPrincipal
from aegis_signing.kms_attestation import KMSAttestation, SIGNING_ALGORITHM
from production import create_app
from services.model_approval_evidence import (
    ModelApprovalEvidenceError,
    S3ApprovalEvidenceSource,
    check_s3_approved_evidence,
)
from services.model_approvals import ModelApprovalConflict, ModelApprovalRow, ModelApprovalStore
from services.model_evaluation_evidence import PREDICATE_TYPE, STATEMENT_TYPE, EvaluationPolicy, MetricRequirement


KEY_ARN = "arn:aws:kms:us-east-1:123456789012:key/12345678-1234-1234-1234-123456789abc"
ARTIFACT_BYTES = b"reviewed model artifact"
ARTIFACT = hashlib.sha256(ARTIFACT_BYTES).hexdigest()


class ApprovalKMS:
    def sign(self, **request):
        return {
            "KeyId": KEY_ARN,
            "SigningAlgorithm": SIGNING_ALGORITHM,
            "Signature": hashlib.sha256(request["Message"]).digest(),
        }

    def verify(self, **request):
        valid = request["Signature"] == hashlib.sha256(request["Message"]).digest()
        return {
            "KeyId": KEY_ARN,
            "SigningAlgorithm": SIGNING_ALGORITHM,
            "SignatureValid": valid,
        }


def build_test_source():
    now = datetime.now(timezone.utc).replace(microsecond=0)
    policy = EvaluationPolicy(
        tenant_id="tenant-a",
        model_name="incident-priority",
        dataset_sha256="d" * 64,
        evaluator_image_sha256="c" * 64,
        signing_key_arn=KEY_ARN,
        kubernetes_namespace="tenant-a-evaluation",
        kubernetes_runtime_class="gvisor",
        max_age_seconds=30 * 24 * 3600,
        metrics=(MetricRequirement("accuracy", "overall", "minimum", "0.9", 1),),
    )
    report_bytes = b'{"metrics":[{"name":"accuracy","slice":"overall","value":1.0,"samples":1}]}'
    statement = {
        "_type": STATEMENT_TYPE,
        "subject": [{"name": policy.model_name, "digest": {"sha256": ARTIFACT}}],
        "predicateType": PREDICATE_TYPE,
        "predicate": {
            "tenant_id": policy.tenant_id,
            "dataset_sha256": policy.dataset_sha256,
            "evaluator_image_sha256": policy.evaluator_image_sha256,
            "policy_sha256": policy.sha256(),
            "report_sha256": hashlib.sha256(report_bytes).hexdigest(),
            "run_id": "approval-test-run",
            "completed_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "execution": {
                "namespace": policy.kubernetes_namespace,
                "pod_uid": "11111111-1111-1111-1111-111111111111",
                "runtime_class": policy.kubernetes_runtime_class,
                "node_name": "worker-a",
                "image_id": "registry.example/evaluator@sha256:" + policy.evaluator_image_sha256,
                "container_id": "containerd://test",
                "started_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "finished_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
            },
        },
    }
    payload = json.dumps(statement, sort_keys=True, separators=(",", ":")).encode()
    signer = KMSAttestation(ApprovalKMS(), KEY_ARN)
    envelope = signer.sign(payload)
    evaluation_sha256 = hashlib.sha256(payload).hexdigest()

    class S3Client:
        def get_object(self, **kwargs):
            assert kwargs == {
                "Bucket": "tenant-models",
                "Key": "models/incident-priority/model.bin",
                "VersionId": "artifact-version-1",
                "ExpectedBucketOwner": "123456789012",
            }
            return {
                "VersionId": "artifact-version-1",
                "ContentLength": len(ARTIFACT_BYTES),
                "Body": io.BytesIO(ARTIFACT_BYTES),
            }

    def resolver(tenant_id, model_name, artifact_sha256, requested_evaluation_sha256):
        if (
            tenant_id != policy.tenant_id or model_name != policy.model_name
            or artifact_sha256 != ARTIFACT
            or requested_evaluation_sha256 != evaluation_sha256
        ):
            raise ModelApprovalEvidenceError("requested model release is not registered")
        return S3ApprovalEvidenceSource(
            client=S3Client(), bucket="tenant-models",
            key="models/incident-priority/model.bin",
            version_id="artifact-version-1", expected_bucket_owner="123456789012",
            artifact_sha256=ARTIFACT, max_bytes=1024, envelope=envelope,
            report_bytes=report_bytes, policy=policy,
            verifier=KMSAttestation(ApprovalKMS(), KEY_ARN),
        )

    return resolver, evaluation_sha256


_TEST_RESOLVER, EVALUATION = build_test_source()


@pytest.fixture
def api(monkeypatch, tmp_path):
    monkeypatch.setenv("AEGIS_AI_DATABASE_URL", f"sqlite:///{tmp_path / 'ai.db'}")
    monkeypatch.setenv("AEGIS_AUTHORIZATION_SOURCES", "custom")
    store = AgentStore(f"sqlite:///{tmp_path / 'agent.db'}")
    runtime = AgentRuntime(store=store)

    def authorize(request, tenant, action, actor):
        return (
            request.headers.get("x-tenant") == tenant
            and action in request.headers.get("x-actions", "").split()
        )

    def resolve(request):
        return AgentPrincipal(principal_id=request.headers.get("x-principal"))

    app = create_app(
        runtime, tenant_authorizer=authorize, principal_resolver=resolve,
        model_approval_evidence_resolver=_TEST_RESOLVER,
    )
    with TestClient(app) as client:
        yield client, store


def headers(
    tenant="tenant-a",
    actions="model_approval_read model_approval_create model_approval_decide",
    principal="operator",
):
    return {"x-tenant": tenant, "x-actions": actions, "x-principal": principal}


def candidate(tenant="tenant-a"):
    return {
        "tenant_id": tenant, "model_name": "incident-priority",
        "artifact_sha256": ARTIFACT, "evaluation_sha256": EVALUATION,
    }


def test_approval_is_tenant_scoped_review_bound_and_durable(api):
    client, store = api
    response = client.post("/models/approvals", json=candidate(), headers=headers(principal="requester"))
    assert response.status_code == 201
    approval = response.json()
    assert approval["requested_by"] == "requester"
    assert approval["status"] == "pending"
    assert approval["evaluation_verified"] is True
    assert approval["authorizes_deployment"] is False
    approval_id = approval["approval_id"]
    path = f"/models/approvals/{approval_id}"
    assert client.get(path, params={"tenant_id": "tenant-b"}, headers=headers("tenant-b")).status_code == 404
    assert client.get("/models/approvals", params={"tenant_id": "tenant-b"}, headers=headers("tenant-b")).json() == []
    review = client.get(path, params={"tenant_id": "tenant-a"}, headers=headers()).json()
    assert review["artifact_sha256"] == ARTIFACT
    assert review["evaluation_sha256"] == EVALUATION
    assert review["artifact_s3_version_id"] == "artifact-version-1"
    assert review["evaluation_report"] == (
        '{"metrics":[{"name":"accuracy","slice":"overall","value":1.0,"samples":1}]}'
    )
    assert review["evaluation_envelope"]["payloadType"] == "application/vnd.in-toto+json"
    cross_tenant = {
        "tenant_id": "tenant-b", "review_sha256": review["review_sha256"],
        "decision": "approve",
    }
    assert client.post(path + "/decision", json=cross_tenant, headers=headers("tenant-b")).status_code == 404
    decision = {"tenant_id": "tenant-a", "review_sha256": "c" * 64, "decision": "approve"}
    assert client.post(path + "/decision", json=decision, headers=headers()).status_code == 409
    decision["review_sha256"] = review["review_sha256"]
    decided = client.post(path + "/decision", json=decision, headers=headers(principal="reviewer"))
    assert decided.status_code == 200
    assert decided.json()["decided_by"] == "reviewer"
    assert decided.json()["status"] == "approved"
    assert decided.json()["authorizes_deployment"] is False
    source = _TEST_RESOLVER(
        "tenant-a", "incident-priority", ARTIFACT, EVALUATION,
    )
    checked = check_s3_approved_evidence(
        ModelApprovalStore(store), source=source,
        tenant_id="tenant-a", approval_id=approval_id,
    )
    assert checked.claims.artifact_sha256 == ARTIFACT
    assert client.post(path + "/decision", json=decision, headers=headers()).status_code == 409
    assert client.get("/models/approvals", params={"tenant_id": "tenant-a"}, headers=headers()).json() == []
    restarted = ModelApprovalStore(AgentStore(store.database_url))
    assert restarted.get("tenant-a", approval_id)["status"] == "approved"


def test_approval_decision_rechecks_s3_artifact_and_signed_evidence(api):
    client, _store = api
    approval = client.post("/models/approvals", json=candidate(), headers=headers()).json()
    original_resolver = client.app.state.model_approval_evidence_resolver

    def changed_evidence(*args):
        source = original_resolver(*args)
        return replace(source, report_bytes=source.report_bytes + b" ")

    client.app.state.model_approval_evidence_resolver = changed_evidence
    decision = {
        "tenant_id": "tenant-a", "review_sha256": approval["review_sha256"],
        "decision": "approve",
    }
    response = client.post(
        f"/models/approvals/{approval['approval_id']}/decision",
        json=decision, headers=headers(principal="reviewer"),
    )
    assert response.status_code == 409
    assert "signed evaluation evidence is invalid" in response.json()["detail"]
    assert client.get(
        f"/models/approvals/{approval['approval_id']}",
        params={"tenant_id": "tenant-a"}, headers=headers(),
    ).json()["status"] == "pending"


def test_model_approval_requires_action_scopes_and_trusted_identity(api):
    client, _store = api
    assert client.post(
        "/models/approvals", json=candidate(), headers=headers(actions="read execute approve")
    ).status_code == 403
    assert client.post("/models/approvals", json=candidate(), headers=headers(principal="")).status_code == 503
    assert client.post("/models/approvals", json=candidate("tenant-b"), headers=headers()).status_code == 403
    approval = client.post("/models/approvals", json=candidate(), headers=headers()).json()
    path = f"/models/approvals/{approval['approval_id']}/decision"
    decision = {"tenant_id": "tenant-a", "review_sha256": approval["review_sha256"], "decision": "approve"}
    assert client.post(
        path, json=decision, headers=headers(actions="model_approval_read model_approval_create")
    ).status_code == 403
    assert client.post(path, json=decision, headers=headers(principal="")).status_code == 503
    assert client.get(
        "/models/approvals", params={"tenant_id": "tenant-a"},
        headers=headers(actions="model_approval_create"),
    ).status_code == 403


def test_model_approval_fails_closed_without_trusted_evidence_resolver(api):
    client, _store = api
    client.app.state.model_approval_evidence_resolver = None
    response = client.post("/models/approvals", json=candidate(), headers=headers())
    assert response.status_code == 503
    assert "trusted model artifact and evaluation resolver" in response.json()["detail"]


def test_model_approval_uses_oidc_tenant_and_exact_action_scopes(monkeypatch, tmp_path):
    from agentic.identity import OIDCTenantIdentity

    monkeypatch.setenv("AEGIS_AUTHORIZATION_SOURCES", "oidc")
    monkeypatch.setenv("OIDC_ISSUER", "https://issuer.example")
    monkeypatch.setenv("OIDC_AUDIENCE", "aegis")
    monkeypatch.setenv("OIDC_JWKS_URI", "https://issuer.example/jwks")
    monkeypatch.setenv("AEGIS_AI_DATABASE_URL", f"sqlite:///{tmp_path / 'ai.db'}")
    monkeypatch.setattr(OIDCTenantIdentity, "_claims", lambda _self, request: {
        "sub": "reviewer", "tenant_id": request.headers.get("x-tenant", ""),
        "scope": request.headers.get("x-scopes", ""),
    })
    runtime = AgentRuntime(store=AgentStore(f"sqlite:///{tmp_path / 'agent.db'}"))
    with TestClient(create_app(runtime, model_approval_evidence_resolver=_TEST_RESOLVER)) as client:
        assert client.post("/models/approvals", json=candidate(), headers={
            "x-tenant": "tenant-a", "x-scopes": "aegis:read",
        }).status_code == 403
        assert client.post("/models/approvals", json=candidate(), headers={
            "x-tenant": "tenant-b", "x-scopes": "aegis:model_approval_create",
        }).status_code == 403
        response = client.post("/models/approvals", json=candidate(), headers={
            "x-tenant": "tenant-a", "x-scopes": "aegis:model_approval_create",
        })
        assert response.status_code == 201
        approval = response.json()
        decision = {
            "tenant_id": "tenant-a", "review_sha256": approval["review_sha256"],
            "decision": "approve",
        }
        path = f"/models/approvals/{approval['approval_id']}/decision"
        assert client.post(path, json=decision, headers={
            "x-tenant": "tenant-a", "x-scopes": "aegis:approve",
        }).status_code == 403
        assert client.post(path, json=decision, headers={
            "x-tenant": "tenant-a", "x-scopes": "aegis:model_approval_decide",
        }).json()["decided_by"] == "reviewer"


@pytest.mark.parametrize("bad_digest", ["A" * 64, "a" * 63, "a" * 64 + "\n", "z" * 64])
def test_invalid_digests_are_rejected(api, bad_digest):
    client, _store = api
    body = {**candidate(), "artifact_sha256": bad_digest}
    assert client.post("/models/approvals", json=body, headers=headers()).status_code == 422


def test_denial_requires_reason_and_forged_actor_is_rejected(api):
    client, _store = api
    assert client.post(
        "/models/approvals", json={**candidate(), "actor": "forged"}, headers=headers()
    ).status_code == 422
    approval = client.post("/models/approvals", json=candidate(), headers=headers()).json()
    decision = {"tenant_id": "tenant-a", "review_sha256": approval["review_sha256"], "decision": "deny"}
    path = f"/models/approvals/{approval['approval_id']}/decision"
    assert client.post(path, json=decision, headers=headers()).status_code == 422
    result = client.post(path, json={**decision, "reason": "Not acceptable"}, headers=headers())
    assert result.json()["status"] == "denied"
    assert result.json()["reason"] == "Not acceptable"


@pytest.mark.parametrize(("field", "value"), [
    ("artifact_sha256", "c" * 64),
    ("evaluation_sha256", "c" * 64),
    ("model_name", "changed-model"),
])
def test_changed_subject_cannot_use_old_review(api, field, value):
    client, store = api
    approval = client.post("/models/approvals", json=candidate(), headers=headers()).json()
    with store.sessions() as session:
        session.execute(
            update(ModelApprovalRow).where(ModelApprovalRow.approval_id == approval["approval_id"])
            .values(**{field: value})
        )
        session.commit()
    decision = {"tenant_id": "tenant-a", "review_sha256": approval["review_sha256"], "decision": "approve"}
    assert client.post(
        f"/models/approvals/{approval['approval_id']}/decision",
        json=decision, headers=headers(),
    ).status_code == 409


def test_competing_decisions_cannot_both_succeed(api):
    client, store = api
    approval = client.post("/models/approvals", json=candidate(), headers=headers()).json()
    approvals = ModelApprovalStore(store)
    barrier = Barrier(2)

    def decide(actor):
        barrier.wait()
        try:
            return approvals.decide(
                "tenant-a", approval["approval_id"], approval["review_sha256"],
                actor, "approve", "",
            )["status"]
        except ModelApprovalConflict:
            return "conflict"

    with ThreadPoolExecutor(max_workers=2) as executor:
        assert sorted(executor.map(decide, ["a", "b"])) == ["approved", "conflict"]


def test_migration_upgrades_existing_agent_database_and_guard(tmp_path):
    database = f"sqlite:///{tmp_path / 'old-agent.db'}"
    config = Config(str(Path(__file__).resolve().parents[1] / "alembic.ini"))
    config.attributes["database_url"] = database
    assert all(len(item.revision) <= 32 for item in ScriptDirectory.from_config(config).walk_revisions())
    command.upgrade(config, "0008_agent_memory_schema")
    engine = create_engine(database)
    with engine.begin() as connection:
        connection.execute(text(
            "INSERT INTO agent_capabilities (name, version, spec_json, spec_hash, updated_at) "
            "VALUES ('existing', '1', '{}', 'digest', '2026-01-01')"
        ))
    with pytest.raises(RuntimeError, match="migrations must be applied"):
        verify_database_schema(database)
    command.upgrade(config, "head")
    verify_database_schema(database)
    assert "model_approvals" in inspect(engine).get_table_names()
    approval_columns = {column["name"] for column in inspect(engine).get_columns("model_approvals")}
    assert {
        "evaluation_verified", "artifact_s3_bucket", "artifact_s3_key",
        "artifact_s3_version_id", "evaluation_envelope_json", "evaluation_report",
    }.issubset(approval_columns)
    with engine.connect() as connection:
        assert connection.scalar(text("SELECT name FROM agent_capabilities")) == "existing"
    command.downgrade(config, "0008_agent_memory_schema")
    assert "model_approvals" not in inspect(engine).get_table_names()
    engine.dispose()
