import asyncio
import time

import pytest
from fastapi.testclient import TestClient

from agentic.deployment import validate_worker_configuration
from agentic.runtime import AgentRuntime, AgentStore, ToolSpec
from agentic.worker import (
    AgentExecutionMessage,
    AgentPrincipal,
    AgentWorker,
    CeleryExecutionDispatcher,
)
from production import create_app


class CollectingDispatcher:
    def __init__(self):
        self.messages = []

    def dispatch(self, message: AgentExecutionMessage):
        self.messages.append(message)
        return f"dispatch-{len(self.messages)}"


class LocalTestSandboxExecutor:
    async def execute(self, _spec, payload, handler):
        return handler(payload)


class CollectingEvidenceAnchorBackend:
    name = "test-transparency-log"

    def __init__(self):
        self.anchors = []

    def anchor(self, run_id, tenant_id, head_sha256):
        proof = {
            "anchor_id": f"anchor-{len(self.anchors) + 1}",
            "run_id": run_id,
            "tenant_id": tenant_id,
            "head_sha256": head_sha256,
        }
        self.anchors.append(proof)
        return proof

    def list_anchors(self, run_id, tenant_id):
        return [
            proof
            for proof in self.anchors
            if proof["run_id"] == run_id and proof["tenant_id"] == tenant_id
        ]

    def verify(self, proof):
        return proof in self.anchors


def test_celery_dispatcher_sends_run_reference():
    class FakeCelery:
        def __init__(self):
            self.call = None

        def send_task(self, name, args):
            self.call = (name, args)
            return type("Result", (), {"id": "celery-task-1"})()

    celery = FakeCelery()
    message = AgentExecutionMessage(
        run_id="run-1",
        tenant_id="tenant-a",
        principal=AgentPrincipal(principal_id="operator"),
    )
    task_id = CeleryExecutionDispatcher(celery).dispatch(message)
    assert task_id == "celery-task-1"
    assert celery.call[0] == "aegis.execute_agent_run"
    assert celery.call[1][0]["run_id"] == "run-1"


def test_configured_celery_dispatcher_routes_to_agent_queue(monkeypatch, tmp_path):
    import celery

    calls = []

    class FakeCelery:
        def __init__(self, *args, **kwargs):
            pass

        def send_task(self, name, args, **kwargs):
            calls.append((name, args, kwargs))
            return type("Result", (), {"id": "queued-1"})()

    monkeypatch.setattr(celery, "Celery", FakeCelery)
    monkeypatch.setenv("CELERY_BROKER_URL", "redis://example.invalid/0")
    monkeypatch.setenv("AEGIS_AGENT_QUEUE", "aegis-agent")
    runtime = AgentRuntime(store=AgentStore(f"sqlite:///{tmp_path / 'queue.db'}"))
    app = create_app(runtime)
    message = AgentExecutionMessage(
        run_id="run-1", tenant_id="tenant-a",
        principal=AgentPrincipal(principal_id="operator"),
    )
    assert app.state.execution_dispatcher.dispatch(message) == "queued-1"
    assert calls[0][0] == "aegis.execute_agent_run"
    assert calls[0][1][0]["run_id"] == "run-1"
    assert calls[0][2] == {"queue": "aegis-agent"}


def test_dispatcher_reaches_worker_on_configured_queue():
    from celery import Celery
    from celery.contrib.testing.worker import start_worker

    celery_app = Celery("agent-queue-test", broker="memory://", backend="cache+memory://")

    @celery_app.task(name="test.execute_agent_run", shared=False)
    def execute_agent_run(payload):
        return payload["run_id"]

    message = AgentExecutionMessage(
        run_id="run-1", tenant_id="tenant-a",
        principal=AgentPrincipal(principal_id="operator"),
    )
    with start_worker(
        celery_app, pool="solo", queues=["aegis-agent"], perform_ping_check=False,
    ):
        task_id = CeleryExecutionDispatcher(
            celery_app, task_name="test.execute_agent_run", queue="aegis-agent"
        ).dispatch(message)
        assert celery_app.AsyncResult(task_id).get(
            timeout=10, disable_sync_subtasks=False
        ) == "run-1"


def test_api_dispatches_to_configured_worker_queue(monkeypatch, tmp_path):
    from celery import Celery
    from celery.contrib.testing.worker import start_worker
    from agentic.worker import register_celery_agent_worker

    monkeypatch.setenv("CELERY_BROKER_URL", "memory://")
    monkeypatch.setenv("CELERY_RESULT_BACKEND", "cache+memory://")
    monkeypatch.setenv("AEGIS_AGENT_QUEUE", "aegis-agent")
    monkeypatch.setenv("AEGIS_AI_DATABASE_URL", f"sqlite:///{tmp_path / 'ai.db'}")
    database_url = f"sqlite:///{tmp_path / 'agent.db'}"
    api_runtime = AgentRuntime(store=AgentStore(database_url))
    worker_runtime = AgentRuntime(store=AgentStore(database_url))
    for runtime in (api_runtime, worker_runtime):
        runtime.register_tool(ToolSpec(name="echo"), lambda payload: payload)
    worker_runtime.store.initialize()
    worker_app = Celery("test_agent_worker", broker="memory://", backend="cache+memory://")
    register_celery_agent_worker(worker_app, AgentWorker(worker_runtime))
    app = create_app(api_runtime, tenant_authorizer=lambda *_args: True)

    with start_worker(
        worker_app, queues=["aegis-agent"], perform_ping_check=False
    ), TestClient(app) as client:
        created = client.post(
            "/agent/runs",
            json={"tenant_id": "tenant-a", "goal": '{"tool":"echo","input":{}}'},
        )
        assert created.status_code == 200
        queued = client.post(
            f"/agent/runs/{created.json()['run_id']}/execute",
            json={"tenant_id": "tenant-a"},
        )
        assert queued.status_code == 200
        task = app.state.execution_dispatcher.celery_app.AsyncResult(
            queued.json()["dispatch_id"]
        )
        assert task.get(timeout=15)["status"] == "SUCCEEDED"
        result = client.get(
            f"/agent/runs/{created.json()['run_id']}",
            params={"tenant_id": "tenant-a"},
        )
        assert result.json()["status"] == "SUCCEEDED"


def test_canonical_health_and_readiness(tmp_path):
    runtime = AgentRuntime(store=AgentStore(f"sqlite:///{tmp_path / 'health.db'}"))
    with TestClient(
        create_app(runtime, tenant_authorizer=lambda *_args: True)
    ) as client:
        assert client.get("/healthz").json() == {"status": "ok"}
        assert client.get("/readyz").json() == {"status": "ready"}


def test_production_requires_action_aware_authorizer(monkeypatch, tmp_path):
    runtime = AgentRuntime(store=AgentStore(f"sqlite:///{tmp_path / 'guard.db'}"))
    app = create_app(runtime)
    monkeypatch.setenv("AEGIS_ENV", "production")
    monkeypatch.setenv("AEGIS_ALLOW_DEV_PROVIDERS", "false")

    with pytest.raises(RuntimeError, match="action-aware tenant authorizer"):
        with TestClient(app):
            pass


@pytest.mark.parametrize(
    ("dev_providers", "dispatcher", "error"),
    [
        ("true", CollectingDispatcher(), "development AI providers"),
        ("false", None, "execution dispatcher"),
        ("false", CollectingDispatcher(), "PostgreSQL agent database"),
    ],
)
def test_production_rejects_unsafe_api_configuration(
    monkeypatch, tmp_path, dev_providers, dispatcher, error
):
    runtime = AgentRuntime(store=AgentStore(f"sqlite:///{tmp_path / 'guard.db'}"))
    app = create_app(
        runtime,
        tenant_authorizer=lambda *_args: True,
        principal_resolver=lambda _request: AgentPrincipal(principal_id="operator"),
        execution_dispatcher=dispatcher,
    )
    monkeypatch.setenv("AEGIS_ENV", "production")
    monkeypatch.setenv("AEGIS_ALLOW_DEV_PROVIDERS", dev_providers)
    with pytest.raises(RuntimeError, match=error):
        with TestClient(app):
            pass


def test_production_initializes_and_checks_all_configured_databases(monkeypatch, tmp_path):
    from sqlalchemy import event

    monkeypatch.setenv("AEGIS_AI_DATABASE_URL", f"sqlite:///{tmp_path / 'ai.db'}")
    runtime = AgentRuntime(store=AgentStore(f"sqlite:///{tmp_path / 'agent.db'}"))
    app = create_app(
        runtime,
        tenant_authorizer=lambda *_args: True,
        principal_resolver=lambda _request: AgentPrincipal(principal_id="operator"),
        execution_dispatcher=CollectingDispatcher(),
    )
    stores = [
        runtime.store,
        app.state.ai_workflow.data_store,
        app.state.ai_core.observability.store,
    ]
    engines = [store.engine for store in stores]
    initialized = []
    for store in stores:
        monkeypatch.setattr(store, "database_url", "postgresql://db/aegis?sslmode=verify-full")
        monkeypatch.setattr(store, "initialize", lambda: initialized.append(True))
    monkeypatch.setenv("AEGIS_ENV", "production")
    monkeypatch.setenv("AEGIS_ALLOW_DEV_PROVIDERS", "false")

    with TestClient(app) as client:
        assert len(initialized) == 3
        assert client.get("/readyz").status_code == 200

        def fail_query(*_args):
            raise RuntimeError("AI database unavailable")

        event.listen(engines[1], "before_cursor_execute", fail_query)
        try:
            assert client.get("/readyz").status_code == 503
        finally:
            event.remove(engines[1], "before_cursor_execute", fail_query)


@pytest.mark.parametrize("unsafe_store", [0, 1, 2])
def test_production_checks_tls_on_actual_stores(monkeypatch, tmp_path, unsafe_store):
    monkeypatch.setenv("AEGIS_AI_DATABASE_URL", f"sqlite:///{tmp_path / 'ai.db'}")
    runtime = AgentRuntime(store=AgentStore(f"sqlite:///{tmp_path / 'agent.db'}"))
    app = create_app(
        runtime,
        tenant_authorizer=lambda *_args: True,
        principal_resolver=lambda _request: AgentPrincipal(principal_id="operator"),
        execution_dispatcher=CollectingDispatcher(),
    )
    stores = [
        runtime.store,
        app.state.ai_workflow.data_store,
        app.state.ai_core.observability.store,
    ]
    for store in stores:
        monkeypatch.setattr(store, "database_url", "postgresql://db/aegis?sslmode=verify-full")
    monkeypatch.setattr(stores[unsafe_store], "database_url", "postgresql://db/aegis")
    monkeypatch.setenv("AEGIS_ENV", "production")
    monkeypatch.setenv("AEGIS_ALLOW_DEV_PROVIDERS", "false")
    monkeypatch.delenv("PGSSLMODE", raising=False)

    with pytest.raises(RuntimeError, match="sslmode=verify-full"):
        with TestClient(app):
            pass


@pytest.mark.parametrize(
    ("database_url", "broker", "queue", "error"),
    [
        ("sqlite:///worker.db", "memory://", "agent", "PostgreSQL"),
        ("postgresql://db/aegis", "", "agent", "CELERY_BROKER_URL"),
        ("postgresql://db/aegis", "memory://", "", "AEGIS_AGENT_QUEUE"),
    ],
)
def test_production_worker_rejects_missing_shared_configuration(
    monkeypatch, database_url, broker, queue, error
):
    monkeypatch.setenv("AEGIS_ENV", "production")
    monkeypatch.setenv("CELERY_BROKER_URL", broker)
    monkeypatch.setenv("AEGIS_AGENT_QUEUE", queue)
    runtime = AgentRuntime(store=AgentStore(database_url))

    with pytest.raises(RuntimeError, match=error):
        validate_worker_configuration(runtime)


def test_legacy_api_flag_does_not_mount_routes(monkeypatch, tmp_path):
    monkeypatch.setenv("AEGIS_MOUNT_LEGACY_API", "true")
    runtime = AgentRuntime(store=AgentStore(f"sqlite:///{tmp_path / 'legacy.db'}"))
    app = create_app(runtime, tenant_authorizer=lambda *_args: True)

    paths = {route.path for route in app.routes}
    assert "/legacy" not in paths
    assert "/healthz" in paths
    assert "/ai/answer" in paths


def test_canonical_agent_endpoint_runs_safe_registered_tool(tmp_path):
    runtime = AgentRuntime(store=AgentStore(f"sqlite:///{tmp_path / 'api.db'}"))
    calls = []
    runtime.register_tool(
        ToolSpec(name="echo", output_schema={"type": "object", "required": ["ok"]}),
        lambda payload: calls.append(payload) or {
            "ok": True,
            "value": payload.get("value"),
        },
    )
    dispatcher = CollectingDispatcher()
    with TestClient(
        create_app(
            runtime,
            tenant_authorizer=lambda *_args: True,
            execution_dispatcher=dispatcher,
        )
    ) as client:
        response = client.post(
            "/agent/runs",
            json={
                "tenant_id": "tenant-a",
                "goal": '{"tool":"echo","input":{"value":"api"}}',
                "idempotency_key": "api-request",
            },
        )
        assert response.status_code == 200
        assert response.json()["status"] == "PENDING"
        assert calls == []
        queued = client.post(
            f"/agent/runs/{response.json()['run_id']}/execute",
            json={"tenant_id": "tenant-a", "role": "admin", "scopes": ["deploy"]},
        )
        assert queued.status_code == 200
        assert queued.json()["status"] == "QUEUED"
    assert dispatcher.messages[0].principal.role == "agent"
    assert dispatcher.messages[0].principal.scopes == []
    result = asyncio.run(AgentWorker(runtime).execute(dispatcher.messages.pop()))
    assert result["status"] == "SUCCEEDED"


def test_agent_api_fails_closed_without_tenant_authorizer(tmp_path):
    runtime = AgentRuntime(store=AgentStore(f"sqlite:///{tmp_path / 'auth.db'}"))
    with TestClient(create_app(runtime)) as client:
        response = client.post(
            "/agent/runs",
            json={"tenant_id": "tenant-a", "goal": '{"tool":"echo","input":{}}'},
        )
    assert response.status_code == 503
    assert response.json()["detail"] == "agent API authorization is not configured"


def test_agent_routes_authorize_tenant_and_hide_cross_tenant_runs(tmp_path):
    runtime = AgentRuntime(store=AgentStore(f"sqlite:///{tmp_path / 'tenant.db'}"))
    run = runtime.create_run("tenant-a", "private goal")

    with TestClient(
        create_app(
            runtime,
            tenant_authorizer=lambda _request, tenant_id, *_args: tenant_id == "tenant-a",
        )
    ) as client:
        denied = client.get(
            f"/agent/runs/{run.run_id}", params={"tenant_id": "tenant-b"}
        )
    assert denied.status_code == 403

    with TestClient(create_app(runtime, tenant_authorizer=lambda *_args: True)) as client:
        hidden_run = client.get(
            f"/agent/runs/{run.run_id}", params={"tenant_id": "tenant-b"}
        )
        hidden_evidence = client.get(
            f"/agent/runs/{run.run_id}/evidence", params={"tenant_id": "tenant-b"}
        )
    assert hidden_run.status_code == 404
    assert hidden_evidence.status_code == 404


def test_run_creation_does_not_execute_without_dispatcher(tmp_path):
    runtime = AgentRuntime(store=AgentStore(f"sqlite:///{tmp_path / 'no-dispatch.db'}"))
    calls = []
    runtime.register_tool(
        ToolSpec(name="echo"),
        lambda payload: calls.append(payload) or {"ok": True},
    )

    with TestClient(
        create_app(runtime, tenant_authorizer=lambda *_args: True)
    ) as client:
        created = client.post(
            "/agent/runs",
            json={
                "tenant_id": "tenant-a",
                "goal": '{"tool":"echo","input":{"value":"not-run"}}',
            },
        )
        execution = client.post(
            f"/agent/runs/{created.json()['run_id']}/execute",
            json={"tenant_id": "tenant-a"},
        )

    assert created.status_code == 200
    assert created.json()["status"] == "PENDING"
    assert execution.status_code == 503
    assert execution.json()["detail"] == "agent execution dispatcher is not configured"
    assert calls == []


def test_operator_read_models_are_authorized_and_return_summaries(tmp_path):
    runtime = AgentRuntime(store=AgentStore(f"sqlite:///{tmp_path / 'operator.db'}"))
    runtime.register_tool(
        ToolSpec(name="echo", idempotent=True),
        lambda _payload: {"ok": True},
    )
    with TestClient(
        create_app(runtime, tenant_authorizer=lambda *_args: True)
    ) as client:
        created = client.post(
            "/agent/runs",
            json={
                "tenant_id": "tenant-a",
                "goal": '{"tool":"echo","input":{"api_key":"must-not-be-returned"}}',
            },
        )
        run_id = created.json()["run_id"]
        listing = client.get("/operator/agent/runs", params={"tenant_id": "tenant-a"})
        timeline = client.get(
            f"/operator/agent/runs/{run_id}/timeline",
            params={"tenant_id": "tenant-a"},
        )
        catalog = client.get(
            "/operator/agent/capabilities", params={"tenant_id": "tenant-a"}
        )
        summary = client.get(
            "/operator/agent/evidence-summary",
            params={"tenant_id": "tenant-a", "run_id": run_id},
        )
    assert listing.status_code == timeline.status_code == catalog.status_code == 200
    assert "goal" not in listing.json()["items"][0]
    assert "must-not-be-returned" not in repr(listing.json())
    assert catalog.json()["items"][0]["name"] == "echo"
    assert summary.json()["count"] >= 1
    assert summary.json()["anchors"] == []


def test_governance_status_reports_posture_and_fails_closed(tmp_path):
    runtime = AgentRuntime(store=AgentStore(f"sqlite:///{tmp_path / 'governance.db'}"))
    dispatcher = CollectingDispatcher()
    with TestClient(
        create_app(
            runtime,
            tenant_authorizer=lambda *_args: True,
            execution_dispatcher=dispatcher,
        )
    ) as client:
        response = client.get(
            "/operator/governance/status", params={"tenant_id": "tenant-a"}
        )
    assert response.status_code == 200
    body = response.json()
    assert body["identity"]["tenant_authorizer_configured"] is True
    assert body["execution"]["execution_dispatcher_configured"] is True
    assert body["policy"]["autonomy_mode"] in {
        "disabled",
        "advisory",
        "supervised",
        "autonomous-for-low-risk",
    }
    assert body["policy"]["policy_version"] == runtime.policy.version

    # Without a configured tenant authorizer, the endpoint must fail closed.
    with TestClient(create_app(runtime)) as unauthorized_client:
        unauthorized = unauthorized_client.get(
            "/operator/governance/status", params={"tenant_id": "tenant-a"}
        )
    assert unauthorized.status_code == 503


def test_periodic_evidence_anchor_is_visible_in_operator_summary(tmp_path, monkeypatch):
    monkeypatch.setenv("AEGIS_EVIDENCE_ANCHOR_INTERVAL_SECONDS", "0.01")
    backend = CollectingEvidenceAnchorBackend()
    runtime = AgentRuntime(
        store=AgentStore(f"sqlite:///{tmp_path / 'anchored-operator.db'}"),
        evidence_anchor_backend=backend,
    )
    run = runtime.create_run("tenant-a", "goal")
    with TestClient(
        create_app(runtime, tenant_authorizer=lambda *_args: True)
    ) as client:
        time.sleep(0.08)
        summary = client.get(
            "/operator/agent/evidence-summary",
            params={"tenant_id": "tenant-a", "run_id": run.run_id},
        )

    assert summary.status_code == 200
    data = summary.json()
    assert data["anchors"][0]["proof"] == backend.anchors[0]
    assert data["integrity"]["anchor_status"] == "verified"


def test_run_can_be_created_then_executed_separately(tmp_path):
    runtime = AgentRuntime(store=AgentStore(f"sqlite:///{tmp_path / 'separate.db'}"))
    calls = []
    runtime.register_tool(
        ToolSpec(name="echo", idempotent=True),
        lambda _payload: calls.append(True) or {"ok": True},
    )
    dispatcher = CollectingDispatcher()
    with TestClient(
        create_app(
            runtime,
            tenant_authorizer=lambda *_args: True,
            execution_dispatcher=dispatcher,
        )
    ) as client:
        created = client.post(
            "/agent/runs/create",
            json={"tenant_id": "tenant-a", "goal": '{"tool":"echo","input":{}}'},
        )
        assert created.status_code == 200
        assert created.json()["status"] == "PENDING"
        executed = client.post(
            f"/agent/runs/{created.json()['run_id']}/execute",
            json={"tenant_id": "tenant-a"},
        )
    assert executed.json()["status"] == "QUEUED"
    assert calls == []
    result = asyncio.run(AgentWorker(runtime).execute(dispatcher.messages.pop()))
    assert executed.status_code == 200
    assert result["status"] == "SUCCEEDED"
    assert calls == [True]


def test_agent_approval_requires_authorized_actor(tmp_path):
    runtime = AgentRuntime(
        store=AgentStore(f"sqlite:///{tmp_path / 'approval.db'}"),
        sandbox_executor=LocalTestSandboxExecutor(),
    )
    runtime.register_tool(
        ToolSpec(name="release", risk_level="high"),
        lambda _payload: {"released": True},
    )
    authorizations = []
    dispatcher = CollectingDispatcher()

    def authorize(request, tenant_id, action, actor):
        authorizations.append((tenant_id, action, actor))
        return (actor == "release-manager" or actor is None) and request.headers.get(
            "x-deny-action"
        ) != action

    with TestClient(
        create_app(
            runtime,
            tenant_authorizer=authorize,
            principal_resolver=lambda _request: AgentPrincipal(
                principal_id="release-manager"
            ),
            execution_dispatcher=dispatcher,
        )
    ) as client:
        created = client.post(
            "/agent/runs",
            json={
                "tenant_id": "tenant-a",
                "goal": '{"tool":"release","input":{}}',
            },
        )
        run_id = created.json()["run_id"]
        assert created.json()["status"] == "PENDING"
        queued = client.post(
            f"/agent/runs/{run_id}/execute",
            json={"tenant_id": "tenant-a"},
        )
        assert queued.status_code == 200
        waiting = asyncio.run(AgentWorker(runtime).execute(dispatcher.messages.pop()))
        assert waiting["status"] == "WAITING_APPROVAL"
        approval_id = runtime.list_approvals(
            "tenant-a", status="pending"
        )[0].approval_id
        review = client.get(
            f"/agent/approvals/{approval_id}", params={"tenant_id": "tenant-a"}
        )
        assert review.status_code == 200
        assert review.json()["approval"]["approval_id"] == approval_id
        assert review.json()["step"]["tool_name"] == "release"
        assert review.json()["step"]["input"] == {}
        assert client.get(
            f"/agent/approvals/{approval_id}", params={"tenant_id": "tenant-b"}
        ).status_code == 404
        assert client.get(
            f"/agent/approvals/{approval_id}", params={"tenant_id": "tenant-a"},
            headers={"x-deny-action": "read"},
        ).status_code == 403
        from agentic.runtime import AgentRunRow
        with runtime.store.sessions() as session:
            row = session.get(AgentRunRow, run_id)
            original_plan = row.plan_json
            row.plan_json = {**original_plan, "plan_id": "changed"}
            session.commit()
        assert client.get(
            f"/agent/approvals/{approval_id}", params={"tenant_id": "tenant-a"}
        ).status_code == 409
        with runtime.store.sessions() as session:
            row = session.get(AgentRunRow, run_id)
            row.plan_json = original_plan
            session.commit()
        wrong_approval = client.post(
            f"/agent/runs/{run_id}/approve",
            json={
                "tenant_id": "tenant-a",
                "approval_id": "different-approval",
                "reason": "should not match",
            },
        )
        assert wrong_approval.status_code == 400
        approved = client.post(
            f"/agent/runs/{run_id}/approve",
            json={
                "tenant_id": "tenant-a",
                "approval_id": approval_id,
                "actor": "attacker-controlled-body-value",
                "reason": "reviewed",
            },
        )
        assert approved.status_code == 200
        assert approved.json()["status"] == "APPROVED"
        queued_resume = client.post(
            f"/agent/runs/{run_id}/execute",
            json={"tenant_id": "tenant-a"},
        )
    assert queued_resume.status_code == 200
    result = asyncio.run(AgentWorker(runtime).execute(dispatcher.messages.pop()))
    assert result["status"] == "SUCCEEDED"
    assert ("tenant-a", "approve", "release-manager") in authorizations
    approval = runtime.list_approvals("tenant-a", status="approved")[0]
    assert approval.actor == "release-manager"
    assert approval.plan_hash and approval.policy_version


def test_new_approval_notification_is_injected_and_evidence_safe(tmp_path):
    runtime = AgentRuntime(store=AgentStore(f"sqlite:///{tmp_path / 'notify.db'}"))
    runtime.register_tool(ToolSpec(name="release", risk_level="high"), lambda _: {})
    notifications = []
    dispatcher = CollectingDispatcher()
    with TestClient(
        create_app(
            runtime,
            tenant_authorizer=lambda *_args: True,
            approval_notifier=lambda approval: notifications.append(approval),
            execution_dispatcher=dispatcher,
        )
    ) as client:
        response = client.post(
            "/agent/runs",
            json={
                "tenant_id": "tenant-a",
                "goal": '{"tool":"release","input":{}}',
            },
        )
        assert response.json()["status"] == "PENDING"
        queued = client.post(
            f"/agent/runs/{response.json()['run_id']}/execute",
            json={"tenant_id": "tenant-a"},
        )
    result = asyncio.run(AgentWorker(runtime).execute(dispatcher.messages.pop()))
    assert queued.json()["status"] == "QUEUED"
    assert result["status"] == "WAITING_APPROVAL"
    assert len(notifications) == 1
    assert notifications[0].tool_name == "release"
    assert any(
        item.kind == "approval_notification"
        for item in runtime.list_evidence(response.json()["run_id"], "tenant-a")
    )


def test_dockerfile_defaults_to_nonroot_uvicorn_service():
    from pathlib import Path

    dockerfile = Path(__file__).parents[1] / "Dockerfile"
    content = dockerfile.read_text()
    dockerignore = Path(__file__).parents[1] / ".dockerignore"
    assert "USER aegis" in content
    assert "EXPOSE 8000" in content
    assert 'uvicorn", "production:app"' in content
    assert "tail -f /dev/null" not in content
    assert "*.patch" in dockerignore.read_text()
