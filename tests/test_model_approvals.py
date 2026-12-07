from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, inspect, text, update

from aegis_db.migrations import verify_database_schema
from agentic.runtime import AgentRuntime, AgentStore
from agentic.worker import AgentPrincipal
from production import create_app
from services.model_approvals import ModelApprovalConflict, ModelApprovalRow, ModelApprovalStore


ARTIFACT = "a" * 64
EVALUATION = "b" * 64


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

    app = create_app(runtime, tenant_authorizer=authorize, principal_resolver=resolve)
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
    assert approval["evaluation_verified"] is False
    assert approval["authorizes_deployment"] is False
    approval_id = approval["approval_id"]
    path = f"/models/approvals/{approval_id}"
    assert client.get(path, params={"tenant_id": "tenant-b"}, headers=headers("tenant-b")).status_code == 404
    assert client.get("/models/approvals", params={"tenant_id": "tenant-b"}, headers=headers("tenant-b")).json() == []
    review = client.get(path, params={"tenant_id": "tenant-a"}, headers=headers()).json()
    assert review["artifact_sha256"] == ARTIFACT
    assert review["evaluation_sha256"] == EVALUATION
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
    assert client.post(path + "/decision", json=decision, headers=headers()).status_code == 409
    assert client.get("/models/approvals", params={"tenant_id": "tenant-a"}, headers=headers()).json() == []
    restarted = ModelApprovalStore(AgentStore(store.database_url))
    assert restarted.get("tenant-a", approval_id)["status"] == "approved"


def test_model_approval_requires_action_scopes_and_trusted_identity(api):
    client, _store = api
    assert client.post("/models/approvals", json=candidate(), headers=headers(actions="read execute approve")).status_code == 403
    assert client.post("/models/approvals", json=candidate(), headers=headers(principal="")).status_code == 503
    assert client.post("/models/approvals", json=candidate("tenant-b"), headers=headers()).status_code == 403
    approval = client.post("/models/approvals", json=candidate(), headers=headers()).json()
    path = f"/models/approvals/{approval['approval_id']}/decision"
    decision = {"tenant_id": "tenant-a", "review_sha256": approval["review_sha256"], "decision": "approve"}
    assert client.post(path, json=decision, headers=headers(actions="model_approval_read model_approval_create")).status_code == 403
    assert client.post(path, json=decision, headers=headers(principal="")).status_code == 503
    assert client.get("/models/approvals", params={"tenant_id": "tenant-a"}, headers=headers(actions="model_approval_create")).status_code == 403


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
    with TestClient(create_app(runtime)) as client:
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
    assert client.post("/models/approvals", json={**candidate(), "actor": "forged"}, headers=headers()).status_code == 422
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
    assert client.post(f"/models/approvals/{approval['approval_id']}/decision", json=decision, headers=headers()).status_code == 409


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
    with engine.connect() as connection:
        assert connection.scalar(text("SELECT name FROM agent_capabilities")) == "existing"
    command.downgrade(config, "0008_agent_memory_schema")
    assert "model_approvals" not in inspect(engine).get_table_names()
    engine.dispose()
