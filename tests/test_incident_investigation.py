from fastapi.testclient import TestClient

from agentic.runtime import AgentRuntime, AgentStore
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
            "tenant_id": "a", "incident": "Database connections fail.",
            "include_source_text": True,
        })

    assert response.status_code == 200
    result = response.json()
    assert result["status"] == "review_required"
    assert result["investigation"] == "The database connection pool is exhausted. [1] [3]"
    assert result["source_texts"] == ["The database connection pool is exhausted."]
    assert response.headers["cache-control"] == "no-store"
    stored = workflow.data_store.get_knowledge_answer("a", result["request_id"])
    assert "The database connection pool is exhausted." not in str(stored)
    assert [citation["document_id"] for citation in result["citations"]] == [own["document_id"]]
    assert other["document_id"] not in str(result["citations"])
    assert result["evaluation"]["sources_retrieved"] == 1
    assert result["evaluation"]["cited_source_numbers"] == ["1"]
    assert result["evaluation"]["invalid_source_numbers"] == ["3"]
    assert result["evaluation"]["lexical_grounding"]["grounded"] is True
    assert ("a", "operator_read") in actions and ("a", "ai_generate") in actions
    assert ("a", "ai_knowledge_read") in actions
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
    assert response.json()["source_texts"] == []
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
        assert client.post(
            "/operator/ai/incidents/investigate",
            json={**body, "include_source_text": True},
            headers={"deny": "ai_knowledge_read"},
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
