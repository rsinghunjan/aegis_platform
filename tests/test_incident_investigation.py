import asyncio
import hashlib

from fastapi.testclient import TestClient

from agentic.runtime import AgentRuntime, AgentStore, DeterministicJSONPlanner, ToolSpec
from agentic.worker import AgentPrincipal, AgentWorker
from production import create_app
from services.ai_storage import AIDataStore
from services.ai_workflow import AIWorkflow, AIWorkflowError
from services.embeddings import LocalHashEmbeddingProvider
from services.inference import ModelRouter
from services.inference.providers import InferenceProvider, InferenceResult


class IncidentProvider(InferenceProvider):
    name = "test-incident"

    def __init__(self):
        self.prompts = []

    def generate(self, request):
        self.prompts.append(request.prompt)
        return InferenceResult(
            text="The database connection pool is exhausted. [1] [3]",
            model=request.model,
            provider=self.name,
            input_tokens=20,
            output_tokens=7,
            latency_ms=1,
        )


def make_client(tmp_path, authorize):
    provider = IncidentProvider()
    workflow = AIWorkflow(
        inference_router=ModelRouter([provider]),
        embedding_provider=LocalHashEmbeddingProvider(dimensions=64),
        data_store=AIDataStore(f"sqlite:///{tmp_path / 'ai.db'}"),
    )
    runtime = AgentRuntime(store=AgentStore(f"sqlite:///{tmp_path / 'agent.db'}"))
    app = create_app(runtime, tenant_authorizer=authorize, ai_workflow=workflow)
    return TestClient(app), workflow, runtime, provider


def test_investigation_is_tenant_scoped_audited_and_advisory(tmp_path, monkeypatch):
    monkeypatch.setenv("AEGIS_GROUNDING_MODE", "warn")
    actions = []

    def authorize(_request, tenant, action, _actor):
        actions.append((tenant, action))
        return True

    client, workflow, runtime, provider = make_client(tmp_path, authorize)
    with client:
        own = client.post("/ai/knowledge", json={
            "tenant_id": "a", "document": "The database connection pool is exhausted."
        }).json()
        other = client.post("/ai/knowledge", json={
            "tenant_id": "b", "document": "A different tenant's private incident."
        }).json()
        response = client.post("/operator/ai/incidents/investigate", json={
            "tenant_id": "a", "incident": "Database connections fail."
        })

    assert response.status_code == 200
    result = response.json()
    assert result["status"] == "review_required"
    assert result["investigation"] == "The database connection pool is exhausted. [1] [3]"
    assert [citation["document_id"] for citation in result["citations"]] == [own["document_id"]]
    assert other["document_id"] not in str(result["citations"])
    assert result["evaluation"]["sources_retrieved"] == 1
    assert result["evaluation"]["cited_source_numbers"] == ["1"]
    assert result["evaluation"]["invalid_source_numbers"] == ["3"]
    assert result["evaluation"]["lexical_grounding"]["grounded"] is True
    assert ("a", "operator_read") in actions and ("a", "ai_generate") in actions
    assert "private incident" not in provider.prompts[0]
    assert "Treat the incident report" in provider.prompts[0]
    assert workflow.list_usage("a")[0]["request_id"] == result["request_id"]
    assert runtime.list_runs("a") == []


def test_investigation_withholds_unsubstantiated_result(tmp_path):
    client, _, runtime, _ = make_client(tmp_path, lambda *_: True)
    with client:
        response = client.post("/operator/ai/incidents/investigate", json={
            "tenant_id": "empty", "incident": "Database connections fail."
        })
    assert response.status_code == 200
    assert response.json()["status"] == "insufficient_evidence"
    assert response.json()["investigation"] is None
    assert response.json()["citations"] == []
    assert response.json()["evaluation"]["lexical_grounding"] is None
    assert "connection pool is exhausted" not in response.text
    assert runtime.list_runs("empty") == []


def test_investigation_requires_both_permissions_and_propagates_failures(tmp_path, monkeypatch):
    client, _, _, provider = make_client(
        tmp_path, lambda request, _tenant, action, _actor: action != request.headers.get("deny")
    )
    body = {"tenant_id": "a", "incident": "Database connections fail."}
    with client:
        for action in ("operator_read", "ai_generate"):
            assert client.post(
                "/operator/ai/incidents/investigate", json=body, headers={"deny": action}
            ).status_code == 403
        assert not provider.prompts
        assert client.post(
            "/operator/ai/incidents/investigate", json={**body, "incident": "  "}
        ).status_code == 422
        assert client.post(
            "/operator/ai/incidents/investigate", json={**body, "execute": True}
        ).status_code == 422

        def fail(*_args, **_kwargs):
            raise AIWorkflowError("provider unavailable")

        monkeypatch.setattr(client.app.state.ai_core, "answer", fail)
        response = client.post("/operator/ai/incidents/investigate", json=body)
        assert response.status_code == 503
        assert response.json()["detail"] == "AI workflow is unavailable"


def test_incident_action_preserves_provenance_and_requires_approval(tmp_path):
    workflow = AIWorkflow(
        inference_router=ModelRouter([IncidentProvider()]),
        embedding_provider=LocalHashEmbeddingProvider(dimensions=64),
        data_store=AIDataStore(f"sqlite:///{tmp_path / 'ai.db'}"),
    )
    agent_url = f"sqlite:///{tmp_path / 'agent.db'}"
    api_runtime = AgentRuntime(store=AgentStore(agent_url), planner=DeterministicJSONPlanner())
    worker_runtime = AgentRuntime(store=AgentStore(agent_url), planner=DeterministicJSONPlanner())
    calls = []
    for runtime in (api_runtime, worker_runtime):
        runtime.register_tool(
            ToolSpec(name="remediate", risk_level="low"),
            lambda payload: calls.append(payload) or {"ok": True},
        )

    class Dispatcher:
        def __init__(self):
            self.messages = []

        def dispatch(self, message):
            self.messages.append(message)
            return "queued"

    dispatcher = Dispatcher()
    app = create_app(
        api_runtime,
        tenant_authorizer=lambda request, _tenant, action, _actor: (
            action != request.headers.get("deny")
        ),
        principal_resolver=lambda _request: AgentPrincipal(principal_id="reviewer"),
        execution_dispatcher=dispatcher,
        ai_workflow=workflow,
    )
    worker = AgentWorker(worker_runtime)
    with TestClient(app) as client:
        document = client.post(
            "/ai/knowledge",
            json={"tenant_id": "a", "document": "The database connection pool is exhausted."},
        ).json()
        investigation = client.post(
            "/operator/ai/incidents/investigate",
            json={"tenant_id": "a", "incident": "Database connections fail."},
        ).json()
        action_body = {
            "tenant_id": "a",
            "answer_request_id": investigation["request_id"],
            "goal": '{"tool":"remediate","input":{"target":"database"}}',
        }
        assert client.post("/ai/actions", json=action_body, headers={"deny": "execute"}).status_code == 403
        assert client.post("/ai/actions", json={**action_body, "tenant_id": "b"}).status_code == 404
        created = client.post("/ai/actions", json=action_body)
        assert created.status_code == 200
        run_id = created.json()["run_id"]
        action = client.get(f"/ai/actions/{run_id}", params={"tenant_id": "a"}).json()
        assert action["knowledge"]["request_id"] == investigation["request_id"]
        assert action["knowledge"]["response_sha256"] == hashlib.sha256(
            investigation["investigation"].encode()
        ).hexdigest()
        assert action["knowledge"]["citations"][0]["document_id"] == document["document_id"]
        assert not calls and not dispatcher.messages

        assert client.post(f"/agent/runs/{run_id}/execute", json={"tenant_id": "a"}).status_code == 200
        assert asyncio.run(worker.execute(dispatcher.messages.pop(0)))["status"] == "WAITING_APPROVAL"
        assert calls == []
        action = client.get(f"/ai/actions/{run_id}", params={"tenant_id": "a"}).json()
        approval_id = action["approvals"][0]["approval_id"]
        decision_url = f"/agent/approvals/{approval_id}/decision"
        decision = {"tenant_id": "a", "decision": "approve"}
        assert client.post(decision_url, json=decision, headers={"deny": "approve"}).status_code == 403
        assert calls == []
        assert client.post(decision_url, json=decision).status_code == 200
        assert calls == []
        assert client.post(f"/agent/runs/{run_id}/resume", json={"tenant_id": "a"}).status_code == 200
        assert asyncio.run(worker.execute(dispatcher.messages.pop(0)))["status"] == "SUCCEEDED"
        assert calls == [{"target": "database"}]
        assert api_runtime.verify_evidence_chain(run_id, "a")["valid"] is True
