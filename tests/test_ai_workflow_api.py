from fastapi.testclient import TestClient
import pytest
from sqlalchemy import create_engine, inspect

from agentic.runtime import AgentRuntime, AgentStore
from production import create_app
from services.ai_storage import AIDataStore
from services.ai_workflow import AIWorkflow, AIWorkflowError
from services.embeddings import LocalHashEmbeddingProvider
from services.inference import EchoProvider, ModelRouter
from services.inference.router import NoProviderAvailableError, RouteAttempt


def test_knowledge_action_preserves_provenance_and_requires_each_approval(
    tmp_path, monkeypatch
):
    import asyncio
    import hashlib

    from agentic.runtime import ToolSpec
    from agentic.worker import AgentPrincipal, AgentWorker

    monkeypatch.setenv("AEGIS_AI_DATABASE_URL", f"sqlite:///{tmp_path / 'core.db'}")
    database_url = f"sqlite:///{tmp_path / 'agent.db'}"
    ai_url = f"sqlite:///{tmp_path / 'ai.db'}"
    workflow = AIWorkflow(
        inference_router=ModelRouter([EchoProvider()]),
        embedding_provider=LocalHashEmbeddingProvider(dimensions=64),
        data_store=AIDataStore(ai_url),
    )
    calls = []
    api_runtime = AgentRuntime(store=AgentStore(database_url))
    worker_runtime = AgentRuntime(store=AgentStore(database_url))
    for runtime in (api_runtime, worker_runtime):
        for name in ("first", "second"):
            runtime.register_tool(
                ToolSpec(name=name),
                lambda payload, name=name: calls.append((name, payload)) or {"ok": True},
            )

    class Dispatcher:
        def __init__(self):
            self.messages = []

        def dispatch(self, message):
            self.messages.append(message)
            return "queued"

    dispatcher = Dispatcher()
    worker = AgentWorker(worker_runtime)
    app = create_app(
        api_runtime,
        tenant_authorizer=lambda request, _tenant, action, _actor: (
            action != request.headers.get("x-deny-action")
        ),
        principal_resolver=lambda _request: AgentPrincipal(principal_id="reviewer"),
        execution_dispatcher=dispatcher,
        ai_workflow=workflow,
    )
    with TestClient(app) as client:
        indexed = client.post(
            "/ai/knowledge",
            json={"tenant_id": "a", "document": "Aegis supports governed actions."},
        ).json()
        answer = client.post(
            "/ai/answer", json={"tenant_id": "a", "query": "What does Aegis support?"}
        ).json()
        goal = '{"steps":[{"tool":"first","input":{"x":1}},{"tool":"second","input":{"x":2}}]}'
        body = {"tenant_id": "a", "answer_request_id": answer["request_id"], "goal": goal}
        assert client.post("/ai/actions", json=body, headers={"x-deny-action": "execute"}).status_code == 403
        assert client.post("/ai/actions", json={**body, "tenant_id": "b"}).status_code == 404
        created = client.post("/ai/actions", json={**body, "citations": []})
        assert created.status_code == 200
        run_id = created.json()["run_id"]
        assert calls == []
        assert client.get(f"/ai/actions/{run_id}", params={"tenant_id": "b"}).status_code == 404
        action = client.get(f"/ai/actions/{run_id}", params={"tenant_id": "a"}).json()
        assert action["knowledge"]["citations"][0]["document_id"] == indexed["document_id"]
        assert action["knowledge"]["response_sha256"] == hashlib.sha256(
            answer["answer"].encode()
        ).hexdigest()
        assert AIDataStore(ai_url).get_knowledge_answer("a", answer["request_id"])["citations"] == answer["citations"]

        assert client.post(
            f"/agent/runs/{run_id}/execute", json={"tenant_id": "a"}
        ).status_code == 200
        assert asyncio.run(worker.execute(dispatcher.messages.pop(0)))["status"] == "WAITING_APPROVAL"
        assert calls == []
        action = client.get(f"/ai/actions/{run_id}", params={"tenant_id": "a"}).json()
        assert action["plan"]["steps"][0]["input"] == {"x": 1}
        first = action["approvals"][0]["approval_id"]
        decision_url = f"/agent/approvals/{first}/decision"
        assert client.post(
            decision_url, json={"tenant_id": "a", "decision": "approve"},
            headers={"x-deny-action": "approve"},
        ).status_code == 403
        assert client.post(decision_url, json={"tenant_id": "b", "decision": "approve"}).status_code == 404
        assert client.post(decision_url, json={"tenant_id": "a", "decision": "approve"}).status_code == 200
        assert client.post(f"/agent/runs/{run_id}/resume", json={"tenant_id": "a"}).status_code == 200
        assert asyncio.run(worker.execute(dispatcher.messages.pop(0)))["status"] == "WAITING_APPROVAL"
        assert calls == [("first", {"x": 1})]
        action = client.get(f"/ai/actions/{run_id}", params={"tenant_id": "a"}).json()
        second = action["approvals"][0]["approval_id"]
        assert second != first
        assert client.post(
            f"/agent/approvals/{second}/decision",
            json={"tenant_id": "a", "decision": "approve"},
        ).status_code == 200
        assert client.post(f"/agent/runs/{run_id}/resume", json={"tenant_id": "a"}).status_code == 200
        assert asyncio.run(worker.execute(dispatcher.messages.pop(0)))["status"] == "SUCCEEDED"
        assert calls == [("first", {"x": 1}), ("second", {"x": 2})]
        assert api_runtime.verify_evidence_chain(run_id, "a")["valid"] is True


def test_knowledge_action_rejects_answer_without_citations(tmp_path):
    workflow = AIWorkflow(
        inference_router=ModelRouter([EchoProvider()]),
        embedding_provider=LocalHashEmbeddingProvider(),
        data_store=AIDataStore(f"sqlite:///{tmp_path / 'ai.db'}"),
    )
    runtime = AgentRuntime(store=AgentStore(f"sqlite:///{tmp_path / 'agent.db'}"))
    with TestClient(create_app(runtime, tenant_authorizer=lambda *_: True, ai_workflow=workflow)) as client:
        answer = client.post(
            "/ai/answer", json={"tenant_id": "a", "query": "No sources?"}
        ).json()
        response = client.post(
            "/ai/actions",
            json={"tenant_id": "a", "answer_request_id": answer["request_id"], "goal": "Review"},
        )
        assert response.status_code == 422
        assert runtime.list_runs("a") == []


def test_ai_storage_adds_trace_column_to_existing_audit_table(tmp_path):
    database_url = f"sqlite:///{tmp_path / 'existing-ai.db'}"
    engine = create_engine(database_url)
    with engine.begin() as connection:
        connection.exec_driver_sql(
            "CREATE TABLE ai_inference_audit ("
            "request_id VARCHAR(36) PRIMARY KEY, tenant_id VARCHAR(128) NOT NULL, "
            "provider VARCHAR(128) NOT NULL, model VARCHAR(256) NOT NULL, "
            "input_tokens INTEGER NOT NULL, output_tokens INTEGER NOT NULL, "
            "latency_ms FLOAT NOT NULL, cost_usd FLOAT NOT NULL, "
            "status VARCHAR(32) NOT NULL, request_sha256 VARCHAR(64) NOT NULL, "
            "response_sha256 VARCHAR(64), error_type VARCHAR(128), "
            "created_at DATETIME NOT NULL)"
        )

    store = AIDataStore(database_url)
    store.initialize()

    assert "trace_id" in {
        column["name"]
        for column in inspect(store.engine).get_columns("ai_inference_audit")
    }


def test_ai_workflow_routes_are_tenant_authorized_and_retrieve_tenant_docs(tmp_path):
    authorizations = []
    traceparent = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"

    def authorize(_request, tenant_id, action, _actor):
        authorizations.append((tenant_id, action))
        return tenant_id == "tenant-a"

    workflow = AIWorkflow(
        inference_router=ModelRouter([EchoProvider()]),
        embedding_provider=LocalHashEmbeddingProvider(dimensions=64),
        data_store=AIDataStore(f"sqlite:///{tmp_path / 'workflow-ai.db'}"),
    )
    runtime = AgentRuntime(store=AgentStore(f"sqlite:///{tmp_path / 'workflow.db'}"))
    with TestClient(
        create_app(runtime, tenant_authorizer=authorize, ai_workflow=workflow)
    ) as client:
        indexed = client.post(
            "/ai/knowledge",
            json={
                "tenant_id": "tenant-a",
                "document": "Aegis combines retrieval with governed AI workflows.",
            },
        )
        denied = client.post(
            "/ai/answer",
            json={"tenant_id": "tenant-b", "query": "What does Aegis combine?"},
        )
        answered = client.post(
            "/ai/answer",
            json={"tenant_id": "tenant-a", "query": "What does Aegis combine?"},
            headers={"traceparent": traceparent},
        )

    assert indexed.status_code == 200
    assert indexed.json()["chunks_indexed"] == 1
    assert denied.status_code == 403
    assert answered.status_code == 200
    assert answered.headers["x-trace-id"] == "4bf92f3577b34da6a3ce929d0e0e4736"
    assert answered.json()["trace_id"] == answered.headers["x-trace-id"]
    assert "Aegis combines retrieval" in answered.json()["answer"]
    assert answered.json()["citations"][0]["document_id"] == indexed.json()["document_id"]
    assert ("tenant-a", "ai_knowledge_write") in authorizations
    assert ("tenant-b", "ai_generate") in authorizations
    assert workflow.list_usage("tenant-a")[0]["trace_id"] == answered.json()["trace_id"]


def test_ai_workflow_rejects_oversized_document(tmp_path):
    workflow = AIWorkflow(
        inference_router=ModelRouter([EchoProvider()]),
        embedding_provider=LocalHashEmbeddingProvider(),
        data_store=AIDataStore(f"sqlite:///{tmp_path / 'limits-ai.db'}"),
    )
    with pytest.raises(ValueError, match="maximum length"):
        workflow.ingest("tenant-a", "x" * (workflow.max_document_chars + 1))
    for _ in range(workflow.max_indexed_chars_per_tenant // workflow.max_document_chars):
        workflow.ingest("tenant-a", "x" * workflow.max_document_chars)
    with pytest.raises(ValueError, match="indexed text limit"):
        workflow.ingest("tenant-a", "x")


def test_ai_workflow_enforces_chunk_quota(tmp_path):
    workflow = AIWorkflow(
        inference_router=ModelRouter([EchoProvider()]),
        embedding_provider=LocalHashEmbeddingProvider(),
        data_store=AIDataStore(f"sqlite:///{tmp_path / 'chunk-limit.db'}"),
    )
    workflow.max_chunks_per_tenant = 1
    indexed = workflow.ingest("tenant-a", "First document.")
    with pytest.raises(ValueError, match="indexed chunk limit"):
        workflow.ingest("tenant-a", "Second document.")
    assert workflow.answer("tenant-a", "First document?")["citations"][0][
        "document_id"
    ] == indexed["document_id"]


def test_concurrent_ingestion_serializes_tenant_quotas(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    class ConcurrentEmbedding(LocalHashEmbeddingProvider):
        barrier = Barrier(8)

        def embed(self, texts):
            self.barrier.wait(timeout=5)
            return super().embed(texts)

    workflow = AIWorkflow(
        inference_router=ModelRouter([EchoProvider()]),
        embedding_provider=ConcurrentEmbedding(),
        data_store=AIDataStore(f"sqlite:///{tmp_path / 'concurrent-ingest.db'}"),
    )
    workflow.max_documents_per_tenant = 2
    workflow.data_store.initialize()

    def ingest(index):
        try:
            workflow.ingest("tenant-a", f"Document {index}.")
            return True
        except ValueError:
            return False

    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(ingest, range(8)))

    assert sum(results) == 2
    assert len(workflow.data_store.vector_store("tenant-a").query([0.0] * 256)) == 2


def test_ai_workflow_keeps_tenant_indexes_isolated(tmp_path):
    workflow = AIWorkflow(
        inference_router=ModelRouter([EchoProvider()]),
        embedding_provider=LocalHashEmbeddingProvider(dimensions=64),
        data_store=AIDataStore(f"sqlite:///{tmp_path / 'isolation-ai.db'}"),
    )
    workflow.ingest("tenant-a", "Private tenant A knowledge.")
    response = workflow.answer("tenant-b", "What is tenant A knowledge?")
    assert response["citations"] == []


def test_ai_workflow_persists_tenant_documents_and_metered_audit(tmp_path, monkeypatch):
    monkeypatch.setenv("AEGIS_LLM_INPUT_COST_PER_1K", "2")
    monkeypatch.setenv("AEGIS_LLM_OUTPUT_COST_PER_1K", "4")
    database_url = f"sqlite:///{tmp_path / 'ai-data.db'}"
    first = AIWorkflow(
        inference_router=ModelRouter([EchoProvider()]),
        embedding_provider=LocalHashEmbeddingProvider(dimensions=64),
        data_store=AIDataStore(database_url),
    )
    indexed = first.ingest("tenant-a", "Aegis stores durable private knowledge.")
    response = first.answer("tenant-a", "What does Aegis store?")
    assert response["cost_usd"] > 0
    assert response["request_id"]

    restarted = AIWorkflow(
        inference_router=ModelRouter([EchoProvider()]),
        embedding_provider=LocalHashEmbeddingProvider(dimensions=64),
        data_store=AIDataStore(database_url),
    )
    answer_after_restart = restarted.answer("tenant-a", "What does Aegis store?")
    assert answer_after_restart["citations"][0]["document_id"] == indexed["document_id"]
    assert restarted.answer("tenant-b", "What does tenant A store?")["citations"] == []
    assert restarted.delete_document("tenant-b", indexed["document_id"]) is False
    restarted.max_documents_per_tenant = 1
    with pytest.raises(ValueError, match="document limit"):
        restarted.ingest("tenant-a", "Quota survives service restart.")
    assert restarted.answer("tenant-a", "What does Aegis store?")["citations"]
    assert restarted.delete_document("tenant-a", indexed["document_id"]) is True
    assert restarted.answer("tenant-a", "What does Aegis store?")["citations"] == []
    usage = restarted.list_usage("tenant-a")
    assert len(usage) == 4
    assert all(record["status"] == "succeeded" for record in usage)
    assert all("request_sha256" in record for record in usage)
    assert all("prompt" not in record and "answer" not in record for record in usage)
    metered_restart_answer = next(
        item for item in usage if item["request_id"] == answer_after_restart["request_id"]
    )
    assert metered_restart_answer["cost_usd"] == answer_after_restart["cost_usd"]
    assert metered_restart_answer["provider"] == "local-echo"


def test_ai_workflow_persists_failed_inference_audit(tmp_path):
    class FailedProvider(EchoProvider):
        name = "failed-test"

        def generate(self, _request):
            raise RuntimeError("provider failure")

    workflow = AIWorkflow(
        inference_router=ModelRouter([FailedProvider()]),
        embedding_provider=LocalHashEmbeddingProvider(),
        data_store=AIDataStore(f"sqlite:///{tmp_path / 'failed-ai.db'}"),
    )
    with pytest.raises(AIWorkflowError, match="AI workflow provider is unavailable"):
        workflow.answer("tenant-a", "A query with private content")
    usage = workflow.list_usage("tenant-a")
    assert len(usage) == 1
    assert usage[0]["status"] == "failed"
    assert usage[0]["error_type"] == "NoProviderAvailableError"
    assert usage[0]["provider"] == "failed-test"
    assert "private content" not in repr(usage[0])


def test_inference_failure_audit_uses_request_local_attempts(tmp_path):
    class InterleavedFailureRouter:
        last_attempts = [RouteAttempt("another-request", False)]

        def generate(self, _request):
            raise NoProviderAvailableError(
                "provider failed", [RouteAttempt("this-request", False)]
            )

    workflow = AIWorkflow(
        inference_router=InterleavedFailureRouter(),
        embedding_provider=LocalHashEmbeddingProvider(),
        data_store=AIDataStore(f"sqlite:///{tmp_path / 'request-local-attempts.db'}"),
    )
    with pytest.raises(AIWorkflowError):
        workflow.answer("tenant-a", "A question")
    assert workflow.list_usage("tenant-a")[0]["provider"] == "this-request"


def test_ai_workflow_retrieval_failure_is_not_reported_as_inference(tmp_path):
    class SwitchableEmbedding(LocalHashEmbeddingProvider):
        fail = False

        def embed(self, texts):
            if self.fail:
                raise RuntimeError("embedding failure")
            return super().embed(texts)

    class CountingProvider(EchoProvider):
        calls = 0

        def generate(self, request):
            self.calls += 1
            return super().generate(request)

    embedding = SwitchableEmbedding()
    provider = CountingProvider()
    workflow = AIWorkflow(
        inference_router=ModelRouter([provider]),
        embedding_provider=embedding,
        data_store=AIDataStore(f"sqlite:///{tmp_path / 'retrieval-failure.db'}"),
    )
    workflow.ingest("tenant-a", "A durable document.")
    embedding.fail = True
    with pytest.raises(AIWorkflowError, match="retrieval is unavailable"):
        workflow.answer("tenant-a", "A question")
    assert provider.calls == 0
    record = workflow.list_usage("tenant-a")[0]
    assert record["status"] == "retrieval_failed"
    assert record["provider"] == "not_invoked"


def test_ai_workflow_ingestion_embedding_failure_is_normalized(tmp_path):
    class FailedEmbedding(LocalHashEmbeddingProvider):
        def embed(self, _texts):
            raise RuntimeError("provider internals")

    workflow = AIWorkflow(
        inference_router=ModelRouter([EchoProvider()]),
        embedding_provider=FailedEmbedding(),
        data_store=AIDataStore(f"sqlite:///{tmp_path / 'failed-ingest-embedding.db'}"),
    )
    with pytest.raises(AIWorkflowError, match="embedding provider is unavailable"):
        workflow.ingest("tenant-a", "An indexable document.")


def test_ai_workflow_audit_storage_failure_returns_clear_error(tmp_path):
    class BrokenAuditStore(AIDataStore):
        def record_inference(self, **_kwargs):
            raise OSError("database details must not reach clients")

    workflow = AIWorkflow(
        inference_router=ModelRouter([EchoProvider()]),
        embedding_provider=LocalHashEmbeddingProvider(),
        data_store=BrokenAuditStore(f"sqlite:///{tmp_path / 'broken-audit.db'}"),
    )
    with pytest.raises(AIWorkflowError, match="audit could not be persisted"):
        workflow.answer("tenant-a", "A metered request")


def test_ai_workflow_api_returns_fixed_error_for_provider_failures(tmp_path):
    class FailingWorkflow:
        def answer(self, *_args):
            raise AIWorkflowError("database credentials must not be exposed")

    runtime = AgentRuntime(store=AgentStore(f"sqlite:///{tmp_path / 'fixed-error.db'}"))
    with TestClient(
        create_app(
            runtime,
            tenant_authorizer=lambda *_args: True,
            ai_workflow=FailingWorkflow(),
        )
    ) as client:
        response = client.post(
            "/ai/answer", json={"tenant_id": "tenant-a", "query": "A question"}
        )
    assert response.status_code == 503
    assert response.json()["detail"] == "AI workflow is unavailable"

def test_inference_gateway_uses_configured_provider_order(monkeypatch):
    from services.inference.gateway import configured_providers

    monkeypatch.setenv("AEGIS_INFERENCE_PROVIDERS", "ollama,echo")
    providers = configured_providers()
    assert [provider.name for provider in providers] == ["ollama", "local-echo"]

    monkeypatch.setenv("AEGIS_INFERENCE_PROVIDERS", "unknown")
    with pytest.raises(ValueError, match="unsupported inference provider"):
        configured_providers()


def test_operator_ai_usage_is_tenant_authorized_and_filtered(tmp_path):
    workflow = AIWorkflow(
        inference_router=ModelRouter([EchoProvider()]),
        embedding_provider=LocalHashEmbeddingProvider(),
        data_store=AIDataStore(f"sqlite:///{tmp_path / 'usage-api.db'}"),
    )
    workflow.answer("tenant-a", "hello")
    workflow.answer("tenant-b", "world")
    runtime = AgentRuntime(store=AgentStore(f"sqlite:///{tmp_path / 'usage-agent.db'}"))
    with TestClient(
        create_app(
            runtime,
            tenant_authorizer=lambda _request, tenant_id, action, _actor: (
                tenant_id == "tenant-a"
                and action in {"operator_read", "ai_knowledge_write"}
            ),
            ai_workflow=workflow,
        )
    ) as client:
        allowed = client.get("/operator/ai/usage", params={"tenant_id": "tenant-a"})
        denied = client.get("/operator/ai/usage", params={"tenant_id": "tenant-b"})
        deleted = client.delete(
            "/ai/knowledge/" + "not-a-document",
            params={"tenant_id": "tenant-a"},
        )
    assert allowed.status_code == 200
    assert all(item["tenant_id"] == "tenant-a" for item in allowed.json()["records"])
    assert denied.status_code == 403
    assert deleted.status_code == 404


def test_ai_endpoints_fail_closed_without_tenant_authorizer(tmp_path):
    runtime = AgentRuntime(store=AgentStore(f"sqlite:///{tmp_path / 'workflow-auth.db'}"))
    with TestClient(create_app(runtime)) as client:
        response = client.post(
            "/ai/knowledge",
            json={"tenant_id": "tenant-a", "document": "Private knowledge"},
        )
    assert response.status_code == 503
    assert response.json()["detail"] == "agent API authorization is not configured"


def test_agent_feedback_is_authorized_and_added_to_evidence_chain(tmp_path):
    runtime = AgentRuntime(store=AgentStore(f"sqlite:///{tmp_path / 'feedback.db'}"))
    run = runtime.create_run("tenant-a", '{"tool":"unused","input":{}}')
    with TestClient(
        create_app(
            runtime,
            tenant_authorizer=lambda _request, tenant_id, _action, _actor: (
                tenant_id == "tenant-a"
            ),
        )
    ) as client:
        response = client.post(
            f"/agent/runs/{run.run_id}/feedback",
            json={
                "tenant_id": "tenant-a",
                "rating": 5,
                "note": "Helpful",
            },
        )
        low_rating = client.post(
            f"/agent/runs/{run.run_id}/feedback",
            json={"tenant_id": "tenant-a", "rating": 1},
        )
        summary = client.get(
            f"/operator/agent/runs/{run.run_id}/feedback-summary",
            params={"tenant_id": "tenant-a"},
        )
        denied_summary = client.get(
            f"/operator/agent/runs/{run.run_id}/feedback-summary",
            params={"tenant_id": "tenant-b"},
        )
    assert response.status_code == 200
    assert low_rating.status_code == 200
    assert summary.status_code == 200
    assert summary.json()["rating_count"] == 2
    assert summary.json()["average_rating"] == 3
    assert summary.json()["tuning_recommendations"][0][
        "requires_human_approval"
    ] is True
    assert denied_summary.status_code == 403
    evidence = runtime.list_evidence(run.run_id, "tenant-a")
    feedback = next(item for item in evidence if item.kind == "user_feedback")
    assert feedback.metadata["rating"] == 5
    assert "Helpful" not in repr(feedback.metadata)
    assert runtime.verify_evidence_chain(run.run_id, "tenant-a")["valid"] is True
