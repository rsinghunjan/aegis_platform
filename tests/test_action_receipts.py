import asyncio
import copy

import pytest
from fastapi.testclient import TestClient

from agentic.runtime import AgentRuntime, AgentStore, ToolSpec
from production import create_app
from services.action_receipts import (
    ActionReceiptError,
    build_action_receipt,
    verify_action_receipt,
)
from services.ai_storage import AIDataStore
from services.ai_workflow import AIWorkflow
from services.embeddings import LocalHashEmbeddingProvider


class ExternalLog:
    name = "test-log"

    def __init__(self):
        self.records = []
        self.available = True

    def anchor(self, run_id, tenant_id, head_sha256):
        proof = {
            "anchor_id": str(len(self.records) + 1), "run_id": run_id,
            "tenant_id": tenant_id, "head_sha256": head_sha256,
        }
        self.records.append(proof)
        return proof

    def list_anchors(self, run_id, tenant_id):
        if not self.available:
            raise RuntimeError("unavailable")
        return [
            item.copy() for item in self.records
            if item["tenant_id"] == tenant_id and item["run_id"] == run_id
        ]

    def verify(self, proof):
        if not self.available:
            raise RuntimeError("unavailable")
        return proof in self.records


def executed_runtime(tmp_path):
    log = ExternalLog()
    runtime = AgentRuntime(
        store=AgentStore(f"sqlite:///{tmp_path / 'agent.db'}"),
        evidence_anchor_backend=log,
    )
    runtime.register_tool(
        ToolSpec(name="inspect", idempotent=True), lambda payload: {"ok": True},
    )
    run = runtime.create_run("tenant-a", '{"tool":"inspect","input":{}}')
    assert asyncio.run(runtime.execute(run.run_id, "tenant-a"))["status"] == "SUCCEEDED"
    return runtime, log, run.run_id


def test_receipt_requires_exact_externally_verified_head(tmp_path):
    runtime, log, run_id = executed_runtime(tmp_path)
    with pytest.raises(ActionReceiptError, match="not been externally anchored"):
        build_action_receipt(runtime, "tenant-a", run_id)
    runtime.anchor_evidence_chain(run_id, "tenant-a")
    receipt = build_action_receipt(runtime, "tenant-a", run_id)
    verify_action_receipt(receipt, log)
    assert receipt["events"][-1]["kind"] == "final_outcome"

    runtime.record_evidence(run_id, "tenant-a", "feedback", {"rating": 1})
    with pytest.raises(ActionReceiptError, match="not been externally anchored"):
        build_action_receipt(runtime, "tenant-a", run_id)
    verify_action_receipt(receipt, log)
    runtime.anchor_evidence_chain(run_id, "tenant-a")
    assert build_action_receipt(runtime, "tenant-a", run_id)["head_sha256"] != receipt["head_sha256"]


def test_receipt_rejects_tampering_and_unavailable_verifier(tmp_path):
    runtime, log, run_id = executed_runtime(tmp_path)
    runtime.anchor_evidence_chain(run_id, "tenant-a")
    receipt = build_action_receipt(runtime, "tenant-a", run_id)
    changed = copy.deepcopy(receipt)
    changed["events"][-1]["metadata"]["status"] = "FAILED"
    with pytest.raises(ActionReceiptError, match="chain is invalid"):
        verify_action_receipt(changed, log)
    changed = copy.deepcopy(receipt)
    changed["tenant_id"] = "tenant-b"
    with pytest.raises(ActionReceiptError, match="external anchor"):
        verify_action_receipt(changed, log)
    log.available = False
    with pytest.raises(ActionReceiptError, match="verification failed"):
        verify_action_receipt(receipt, log)


def test_approved_action_receipt_binds_plan_approval_and_call(tmp_path):
    class TestSandbox:
        async def execute(self, _spec, payload, handler):
            return handler(payload)

    log = ExternalLog()
    runtime = AgentRuntime(
        store=AgentStore(f"sqlite:///{tmp_path / 'approved.db'}"),
        evidence_anchor_backend=log, sandbox_executor=TestSandbox(),
    )
    runtime.register_tool(
        ToolSpec(name="release", risk_level="high"), lambda payload: {"ok": True},
    )
    run = runtime.create_run("tenant-a", '{"tool":"release","input":{"revision":"known-good"}}')
    assert asyncio.run(runtime.execute(run.run_id, "tenant-a"))["status"] == "WAITING_APPROVAL"
    runtime.approve(run.run_id, "tenant-a", "operator")
    assert asyncio.run(runtime.resume(run.run_id, "tenant-a"))["status"] == "SUCCEEDED"
    runtime.anchor_evidence_chain(run.run_id, "tenant-a")
    receipt = build_action_receipt(runtime, "tenant-a", run.run_id)
    events = {event["kind"]: event["metadata"] for event in receipt["events"]}
    assert events["plan"]["plan_hash"] == events["approval"]["plan_hash"]
    assert events["approval"]["plan_hash"] == events["tool_call"]["plan_hash"]
    assert events["approval"]["approval_id"] == events["tool_call"]["approval_id"]
    assert events["approval"]["capability_version"] == events["tool_call"]["capability_version"]
    assert events["approval"]["policy_version"] == events["tool_call"]["policy_version"]
    assert events["tool_call"]["input_hash"] == events["tool_result"]["input_hash"]
    assert events["approval"]["expires_at_utc"].endswith("Z")


def test_receipt_endpoint_authorizes_tenant_and_fails_closed(tmp_path):
    runtime, _log, run_id = executed_runtime(tmp_path)
    workflow = AIWorkflow(
        embedding_provider=LocalHashEmbeddingProvider(dimensions=64),
        data_store=AIDataStore(f"sqlite:///{tmp_path / 'ai.db'}"),
    )
    app = create_app(
        runtime, ai_workflow=workflow,
        tenant_authorizer=lambda request, tenant, action, _actor: (
            tenant == "tenant-a" and action != request.headers.get("deny")
        ),
    )
    path = f"/operator/agent/runs/{run_id}/receipt?tenant_id=tenant-a"
    with TestClient(app) as client:
        assert client.get(path, headers={"deny": "read"}).status_code == 403
        assert client.get(path).status_code == 503
        assert client.get(path.replace("tenant-a", "tenant-b")).status_code == 403
        runtime.anchor_evidence_chain(run_id, "tenant-a")
        response = client.get(path)
        assert response.status_code == 200
        assert response.headers["cache-control"] == "no-store"
        assert response.json()["run_id"] == run_id
