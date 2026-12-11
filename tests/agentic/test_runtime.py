import asyncio
import json

import pytest
from sqlalchemy import select

import agentic.evidence_anchor as evidence_anchor
from agentic.runtime import (
    AgentPolicyGate,
    AgentRuntime,
    AgentRuntimeError,
    AgentStore,
    AgentRunRow,
    EvidenceRow,
    PlanStepRow,
    PolicyDecisionRow,
    ToolCallRow,
    ToolSpec,
)
from agentic.evidence_anchor import HttpTransparencyLogBackend
from agentic.worker import AgentExecutionMessage, AgentPrincipal, AgentWorker
from services.observability.tracing import get_trace_id


def make_runtime(path, **kwargs):
    kwargs.setdefault("sandbox_executor", LocalTestSandboxExecutor())
    return AgentRuntime(store=AgentStore(f"sqlite:///{path}"), **kwargs)


class LocalTestSandboxExecutor:
    async def execute(self, _spec, payload, handler):
        return handler(payload)


def test_agent_worker_continues_propagated_trace_context():
    class TraceRuntime:
        async def execute(self, *_args, **_kwargs):
            return {"trace_id": get_trace_id()}

    message = AgentExecutionMessage(
        run_id="run-1",
        tenant_id="tenant-a",
        principal=AgentPrincipal(),
        traceparent="00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
    )

    result = asyncio.run(AgentWorker(TraceRuntime()).execute(message))

    assert result["trace_id"] == "4bf92f3577b34da6a3ce929d0e0e4736"


class FakeEvidenceAnchorBackend:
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


def test_http_transparency_log_adapter_round_trip(monkeypatch):
    receipt = {
        "anchor_id": "log-entry-1",
        "run_id": "run-1",
        "tenant_id": "tenant-a",
        "head_sha256": "a" * 64,
    }
    requests = []

    class Response:
        def __init__(self, value):
            self.value = value

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def read(self, _limit):
            return json.dumps(self.value).encode()

    def fake_urlopen(request, timeout):
        requests.append((request.get_method(), request.full_url, timeout))
        if request.get_method() == "POST":
            return Response(receipt)
        if "?" in request.full_url:
            return Response({"anchors": [receipt]})
        return Response(receipt)

    monkeypatch.setattr(evidence_anchor, "_open_without_redirects", fake_urlopen)
    backend = HttpTransparencyLogBackend("https://audit.example")

    assert backend.anchor("run-1", "tenant-a", "a" * 64) == receipt
    assert backend.list_anchors("run-1", "tenant-a") == [receipt]
    assert backend.verify(receipt) is True
    assert backend.verify({**receipt, "invented": "unverified"}) is False
    assert len(requests) == 4
    assert all(url.startswith("https://audit.example/") for _, url, _ in requests)


def test_create_plan_execute_verify_and_persist(tmp_path):
    runtime = make_runtime(tmp_path / "agent.db")
    runtime.register_tool(
        ToolSpec(
            name="safe_echo",
            input_schema={"type": "object", "required": ["text"]},
            output_schema={"type": "object", "required": ["ok"]},
            idempotent=True,
            max_cost=0.2,
        ),
        lambda payload: {"ok": True, "echo": payload["text"]},
    )
    goal = '{"tool":"safe_echo","input":{"text":"hello"},"acceptance":{"required_keys":["ok"]}}'
    run = runtime.create_run("tenant-a", goal, budget=1, idempotency_key="once")
    duplicate = runtime.create_run("tenant-a", goal, budget=1, idempotency_key="once")
    assert duplicate.run_id == run.run_id

    result = asyncio.run(runtime.execute(run.run_id, "tenant-a"))
    assert result["status"] == "SUCCEEDED"
    assert runtime.get_run(run.run_id, "tenant-a").spent_cost == 0.2
    evidence = runtime.list_evidence(run.run_id, "tenant-a")
    assert {item.kind for item in evidence} >= {
        "plan",
        "policy_decision",
        "tool_result",
        "final_outcome",
    }
    chain = runtime.verify_evidence_chain(run.run_id, "tenant-a")
    assert chain["valid"] is True
    assert chain["count"] == len(evidence)
    assert chain["head_sha256"]
    with runtime.store.sessions() as session:
        assert len(session.scalars(select(ToolCallRow)).all()) == 1
        assert len(session.scalars(select(PolicyDecisionRow)).all()) == 1
        row = session.get(AgentRunRow, run.run_id)
        assert row.status == "SUCCEEDED"


def test_high_risk_requires_explicit_approval_and_resumes(tmp_path):
    path = tmp_path / "resume.db"
    calls = []
    runtime = make_runtime(path)
    runtime.register_tool(
        ToolSpec(name="release", risk_level="high", idempotent=True),
        lambda payload: calls.append(payload) or {"released": True},
    )
    run = runtime.create_run(
        "tenant-a", '{"tool":"release","input":{"artifact":"model-v1"}}'
    )
    waiting = asyncio.run(runtime.execute(run.run_id, "tenant-a"))
    assert waiting["status"] == "WAITING_APPROVAL"
    assert calls == []

    resumed_runtime = make_runtime(path)
    resumed_runtime.register_tool(
        ToolSpec(name="release", risk_level="high", idempotent=True),
        lambda payload: calls.append(payload) or {"released": True},
    )
    resumed_runtime.approve(run.run_id, "tenant-a", "release-manager", "approved")
    result = asyncio.run(resumed_runtime.resume(run.run_id, "tenant-a", autonomous=False))
    assert result["status"] == "SUCCEEDED"
    assert len(calls) == 1
    decisions = [
        item.metadata["action"]
        for item in resumed_runtime.list_evidence(run.run_id, "tenant-a")
        if item.kind == "policy_decision"
    ]
    assert decisions == ["review", "allow"]


def test_knowledge_action_approval_cannot_override_policy_denial(tmp_path):
    runtime = make_runtime(tmp_path / "knowledge-policy.db")
    calls = []
    runtime.register_tool(
        ToolSpec(name="restricted", allowed_tenants=["another-tenant"]),
        lambda payload: calls.append(payload),
    )
    run = runtime.create_run(
        "tenant-a", '{"tool":"restricted","input":{}}',
        knowledge_context={"request_id": "answer", "citations": [{"document_id": "doc"}]},
    )
    result = asyncio.run(runtime.execute(run.run_id, "tenant-a"))
    assert result["status"] == "BLOCKED"
    assert calls == []
    assert runtime.list_approvals("tenant-a") == []


def test_knowledge_action_defers_policy_obligations_until_approval(tmp_path):
    from aegis_policy.contracts import EngineDecisionRecord, Obligation, PolicyDecision

    class ObligationEngine:
        engine_name = "opa-central-http"
        bundle_sha256 = "bundle-v1"

        def evaluate(self, _policy_input):
            return EngineDecisionRecord(
                engine=self.engine_name,
                decision=PolicyDecision(
                    allow=True, obligations=(Obligation(type="record_ticket"),)
                ),
                bundle_sha256=self.bundle_sha256,
            )

    obligations = []
    policy = AgentPolicyGate(
        engines=(ObligationEngine(),),
        obligation_handler=lambda obligation: obligations.append(obligation.type) or True,
    )
    runtime = make_runtime(tmp_path / "knowledge-obligation.db", policy=policy)
    runtime.register_tool(ToolSpec(name="safe"), lambda _payload: {"ok": True})
    run = runtime.create_run(
        "tenant-a", '{"tool":"safe","input":{}}',
        knowledge_context={"request_id": "answer", "citations": [{"document_id": "doc"}]},
    )
    assert asyncio.run(runtime.execute(run.run_id, "tenant-a"))["status"] == "WAITING_APPROVAL"
    assert obligations == []
    runtime.approve(run.run_id, "tenant-a", "reviewer")
    assert asyncio.run(runtime.resume(run.run_id, "tenant-a"))["status"] == "SUCCEEDED"
    assert obligations == ["record_ticket"]


def test_knowledge_action_is_not_created_if_provenance_cannot_be_recorded(
    tmp_path, monkeypatch
):
    runtime = make_runtime(tmp_path / "knowledge-atomic.db")
    add_evidence = runtime._add_evidence

    def fail_provenance(session, run, kind, metadata):
        if kind == "knowledge_action":
            raise AgentRuntimeError("provenance unavailable")
        return add_evidence(session, run, kind, metadata)

    monkeypatch.setattr(runtime, "_add_evidence", fail_provenance)
    with pytest.raises(AgentRuntimeError, match="provenance unavailable"):
        runtime.create_run(
            "tenant-a", "goal",
            knowledge_context={"request_id": "answer", "citations": [{"document_id": "doc"}]},
        )
    assert runtime.list_runs("tenant-a") == []


def test_denied_knowledge_action_never_invokes_tool(tmp_path):
    runtime = make_runtime(tmp_path / "knowledge-deny.db")
    calls = []
    runtime.register_tool(ToolSpec(name="safe"), lambda payload: calls.append(payload))
    run = runtime.create_run(
        "tenant-a", '{"tool":"safe","input":{}}',
        knowledge_context={"request_id": "answer", "citations": [{"document_id": "doc"}]},
    )
    assert asyncio.run(runtime.execute(run.run_id, "tenant-a"))["status"] == "WAITING_APPROVAL"
    approval = runtime.list_approvals("tenant-a", "pending")[0]
    runtime.deny(
        run.run_id, "tenant-a", "reviewer", "not approved", approval_id=approval.approval_id
    )
    assert asyncio.run(runtime.resume(run.run_id, "tenant-a"))["status"] == "BLOCKED"
    assert calls == []


@pytest.mark.parametrize(
    ("risk_level", "sandbox_required"),
    [("high", False), ("medium", True)],
)
def test_sandboxed_tool_is_dispatched_through_sandbox_executor(
    tmp_path, risk_level, sandbox_required
):
    dispatched = []

    class RecordingSandboxExecutor:
        async def execute(self, spec, payload, handler):
            dispatched.append((spec.name, payload))
            return handler(payload)

    runtime = make_runtime(
        tmp_path / "sandbox-dispatch.db",
        sandbox_executor=RecordingSandboxExecutor(),
    )
    runtime.register_tool(
        ToolSpec(
            name="release",
            risk_level=risk_level,
            sandbox_required=sandbox_required,
        ),
        lambda payload: {"released": payload["artifact"]},
    )
    run = runtime.create_run(
        "tenant-a",
        '{"tool":"release","input":{"artifact":"model-v1"}}',
    )
    assert asyncio.run(runtime.execute(run.run_id, "tenant-a"))[
        "status"
    ] == "WAITING_APPROVAL"
    runtime.approve(run.run_id, "tenant-a", "release-manager")

    result = asyncio.run(runtime.resume(run.run_id, "tenant-a", autonomous=False))

    assert result["status"] == "SUCCEEDED"
    assert dispatched == [("release", {"artifact": "model-v1"})]


def test_high_risk_approval_is_bound_to_a_single_plan_step(tmp_path):
    runtime = make_runtime(tmp_path / "step-approval.db")
    calls = []
    for name in ("release_a", "release_b"):
        runtime.register_tool(
            ToolSpec(name=name, risk_level="high"),
            lambda _payload, name=name: calls.append(name) or {"released": name},
        )
    goal = (
        '{"steps":['
        '{"tool":"release_a","input":{}},'
        '{"tool":"release_b","input":{}}]}'
    )
    run = runtime.create_run("tenant-a", goal)
    assert asyncio.run(runtime.execute(run.run_id, "tenant-a"))["status"] == "WAITING_APPROVAL"

    runtime.approve(run.run_id, "tenant-a", "operator-a")
    second_review = asyncio.run(
        runtime.resume(run.run_id, "tenant-a", autonomous=False)
    )
    assert second_review["status"] == "WAITING_APPROVAL"
    assert calls == ["release_a"]

    runtime.approve(run.run_id, "tenant-a", "operator-b")
    assert asyncio.run(
        runtime.resume(run.run_id, "tenant-a", autonomous=False)
    )["status"] == "SUCCEEDED"
    assert calls == ["release_a", "release_b"]


def test_approval_is_invalidated_when_policy_or_plan_changes(tmp_path):
    runtime = make_runtime(tmp_path / "approval-context.db")
    runtime.register_tool(ToolSpec(name="publish", risk_level="high"), lambda _: {})
    run = runtime.create_run("tenant-a", '{"tool":"publish","input":{}}')
    assert asyncio.run(runtime.execute(run.run_id, "tenant-a"))["status"] == "WAITING_APPROVAL"
    approval = runtime.approve(run.run_id, "tenant-a", "reviewer")
    assert approval.plan_hash
    assert approval.policy_version == runtime.policy.version

    runtime.policy.autonomy_mode = "supervised"
    assert asyncio.run(runtime.resume(run.run_id, "tenant-a"))["status"] == "WAITING_APPROVAL"


def test_evidence_chain_detects_tampering(tmp_path):
    runtime = make_runtime(tmp_path / "evidence-tamper.db")
    run = runtime.create_run("tenant-a", "goal")
    assert runtime.verify_evidence_chain(run.run_id, "tenant-a")["valid"] is True
    with runtime.store.sessions() as session:
        evidence = session.query(EvidenceRow).filter_by(run_id=run.run_id).one()
        evidence.metadata_json = {"goal_sha256": "tampered"}
        session.commit()
    assert runtime.verify_evidence_chain(run.run_id, "tenant-a")["valid"] is False


def test_external_evidence_anchor_is_persisted_and_verified(tmp_path):
    backend = FakeEvidenceAnchorBackend()
    runtime = make_runtime(
        tmp_path / "external-evidence.db", evidence_anchor_backend=backend
    )
    run = runtime.create_run("tenant-a", "goal")

    unanchored = runtime.verify_evidence_chain(run.run_id, "tenant-a")
    assert unanchored["local_valid"] is True
    assert unanchored["anchor_status"] == "unanchored"
    assert unanchored["valid"] is False

    result = runtime.anchor_evidence_chain(run.run_id, "tenant-a")
    integrity = runtime.verify_evidence_chain(run.run_id, "tenant-a")

    assert result["anchored"] is True
    assert len(backend.anchors) == 1
    assert integrity["valid"] is True
    assert integrity["anchor_status"] == "verified"
    assert integrity["anchors"] == backend.anchors
    anchors = runtime.list_evidence_anchors(run.run_id, "tenant-a")
    assert anchors[0]["proof"] == backend.anchors[0]
    assert runtime.anchor_pending_evidence() == 0


def test_external_anchor_detects_deleted_local_evidence(tmp_path):
    backend = FakeEvidenceAnchorBackend()
    runtime = make_runtime(
        tmp_path / "external-evidence-deletion.db",
        evidence_anchor_backend=backend,
    )
    run = runtime.create_run("tenant-a", "goal")
    runtime.anchor_evidence_chain(run.run_id, "tenant-a")
    with runtime.store.sessions() as session:
        session.query(EvidenceRow).filter_by(run_id=run.run_id).delete()
        session.commit()

    integrity = runtime.verify_evidence_chain(run.run_id, "tenant-a")
    assert integrity["local_valid"] is True
    assert integrity["external_anchor_valid"] is False
    assert integrity["anchor_status"] == "mismatch"
    assert integrity["valid"] is False


def test_policy_engine_decisions_are_enforced_and_recorded(tmp_path):
    from aegis_policy.contracts import (
        EngineDecisionRecord,
        PolicyDecision,
    )

    class DenyEngine:
        engine_name = "opa-central-http"
        bundle_sha256 = "bundle-v1"

        def evaluate(self, policy_input):
            assert policy_input.request.action == "agent.run"
            assert policy_input.request.actor.org_id == "tenant-a"
            assert policy_input.resource.id == "protected"
            return EngineDecisionRecord(
                engine="opa-central-http",
                decision=PolicyDecision(allow=False, reason="denied_by_test"),
                bundle_sha256=self.bundle_sha256,
            )

    runtime = make_runtime(
        tmp_path / "external-policy.db",
        policy=AgentPolicyGate(engines=(DenyEngine(),)),
    )
    called = []
    runtime.register_tool(
        ToolSpec(name="protected"),
        lambda _payload: called.append(True) or {"ok": True},
    )
    run = runtime.create_run("tenant-a", '{"tool":"protected","input":{}}')
    result = asyncio.run(runtime.execute(run.run_id, "tenant-a"))
    assert result["status"] == "BLOCKED"
    assert called == []
    decision_evidence = [
        item for item in runtime.list_evidence(run.run_id, "tenant-a")
        if item.kind == "policy_decision"
    ][0]
    assert decision_evidence.metadata["policy_version"] == runtime.policy.version
    policy_evaluation = decision_evidence.metadata["policy_evaluation"]
    assert policy_evaluation["engines"][0]["bundle_sha256"] == "bundle-v1"
    assert policy_evaluation["engines"][0]["decision"] == "deny"


def test_policy_obligations_fail_closed_without_handler(tmp_path):
    from aegis_policy.contracts import (
        EngineDecisionRecord,
        Obligation,
        PolicyDecision,
    )

    class ObligationEngine:
        engine_name = "opa-central-http"
        bundle_sha256 = "bundle-v1"

        def evaluate(self, _policy_input):
            return EngineDecisionRecord(
                engine="opa-central-http",
                decision=PolicyDecision(
                    allow=True,
                    obligations=(Obligation(type="change_ticket"),),
                ),
                bundle_sha256=self.bundle_sha256,
            )

    runtime = make_runtime(
        tmp_path / "obligation-policy.db",
        policy=AgentPolicyGate(engines=(ObligationEngine(),)),
    )
    called = []
    runtime.register_tool(
        ToolSpec(name="deploy"),
        lambda _payload: called.append(True) or {"ok": True},
    )
    run = runtime.create_run("tenant-a", '{"tool":"deploy","input":{}}')
    result = asyncio.run(runtime.execute(run.run_id, "tenant-a"))
    assert result["status"] == "BLOCKED"
    assert result["reason"] == "unhandled_obligation:change_ticket"
    assert called == []


def test_policy_obligations_wait_for_required_human_approval(tmp_path):
    from aegis_policy.contracts import (
        EngineDecisionRecord,
        Obligation,
        PolicyDecision,
    )

    class ObligationEngine:
        engine_name = "opa-central-http"
        bundle_sha256 = "bundle-v1"

        def evaluate(self, _policy_input):
            return EngineDecisionRecord(
                engine="opa-central-http",
                decision=PolicyDecision(
                    allow=True,
                    obligations=(Obligation(type="record_ticket"),),
                ),
                bundle_sha256=self.bundle_sha256,
            )

    completed_obligations = []
    policy = AgentPolicyGate(
        engines=(ObligationEngine(),),
        obligation_handler=lambda obligation: (
            completed_obligations.append(obligation.type) or True
        ),
    )
    runtime = make_runtime(tmp_path / "approval-obligation.db", policy=policy)
    tool_calls = []
    runtime.register_tool(
        ToolSpec(name="publish", risk_level="high"),
        lambda _payload: tool_calls.append(True) or {"ok": True},
    )
    run = runtime.create_run("tenant-a", '{"tool":"publish","input":{}}')
    waiting = asyncio.run(runtime.execute(run.run_id, "tenant-a"))
    assert waiting["status"] == "WAITING_APPROVAL"
    assert completed_obligations == []
    assert tool_calls == []

    runtime.approve(run.run_id, "tenant-a", "reviewer")
    result = asyncio.run(
        runtime.resume(run.run_id, "tenant-a", autonomous=False)
    )
    assert result["status"] == "SUCCEEDED"
    assert completed_obligations == ["record_ticket"]
    assert tool_calls == [True]


def test_global_autonomy_kill_switch_blocks(tmp_path):
    runtime = make_runtime(
        tmp_path / "disabled.db",
        policy=AgentPolicyGate(autonomy_enabled=False),
    )
    called = []
    runtime.register_tool(
        ToolSpec(name="inspect", risk_level="low"),
        lambda payload: called.append(payload) or {"ok": True},
    )
    run = runtime.create_run("tenant-a", '{"tool":"inspect","input":{}}')
    result = asyncio.run(runtime.execute(run.run_id, "tenant-a"))
    assert result["status"] == "BLOCKED"
    assert result["reason"] == "global_autonomy_disabled"
    assert called == []


def test_policy_restrictions_and_idempotency_key_mismatch(tmp_path):
    runtime = make_runtime(tmp_path / "policy.db")
    runtime.register_tool(
        ToolSpec(
            name="admin_action",
            allowed_roles=["admin"],
            allowed_environments=["prod"],
            allowed_tenants=["tenant-b"],
            allowed_scopes=["deploy"],
        ),
        lambda payload: {"ok": True},
    )
    run = runtime.create_run(
        "tenant-a",
        '{"tool":"admin_action","input":{}}',
        idempotency_key="key",
    )
    result = asyncio.run(runtime.execute(run.run_id, "tenant-a"))
    assert result["status"] == "BLOCKED"
    with pytest.raises(AgentRuntimeError, match="different goal"):
        runtime.create_run("tenant-a", "changed", idempotency_key="key")


def test_idempotent_tool_retry_and_verification_failure(tmp_path):
    runtime = make_runtime(tmp_path / "retry.db", max_retries=1)
    attempts = []

    def flaky(_payload):
        attempts.append(1)
        return {"ok": len(attempts) > 1}

    runtime.register_tool(
        ToolSpec(
            name="flaky",
            idempotent=True,
            output_schema={"type": "object", "required": ["ok"]},
            max_cost=0,
        ),
        flaky,
    )
    run = runtime.create_run(
        "tenant-a",
        '{"tool":"flaky","input":{},"acceptance":{"equals":{"ok":true}}}',
    )
    result = asyncio.run(runtime.execute(run.run_id, "tenant-a"))
    assert result["status"] == "SUCCEEDED"
    assert len(attempts) == 2


def test_async_tool_timeout_enters_recovery(tmp_path):
    runtime = make_runtime(
        tmp_path / "timeout.db", max_retries=0, step_timeout=0.01
    )
    calls = []

    async def slow(_payload):
        calls.append("slow")
        await asyncio.sleep(1)
        return {"ok": True}

    runtime.register_tool(ToolSpec(name="slow", idempotent=True), slow)
    runtime.register_tool(
        ToolSpec(name="fallback", idempotent=True),
        lambda _payload: {"recovered": True},
    )
    goal = (
        '{"tool":"slow","input":{},'
        '"recovery_steps":[{"tool":"fallback","input":{}}]}'
    )
    run = runtime.create_run("tenant-a", goal)
    result = asyncio.run(runtime.execute(run.run_id, "tenant-a"))
    assert result["status"] == "REPLANNING"
    assert calls == ["slow"]
    assert asyncio.run(runtime.resume(run.run_id, "tenant-a"))["status"] == "SUCCEEDED"


def test_unregistered_planner_tool_is_rejected(tmp_path):
    runtime = make_runtime(tmp_path / "invalid.db")
    run = runtime.create_run("tenant-a", '{"tool":"shell","input":{"cmd":"whoami"}}')
    with pytest.raises(AgentRuntimeError, match="unregistered tool"):
        asyncio.run(runtime.execute(run.run_id, "tenant-a"))


def test_failed_non_idempotent_step_uses_bounded_recovery_plan(tmp_path):
    runtime = make_runtime(tmp_path / "recovery.db")
    attempts = []

    def fail_once(_payload):
        attempts.append("initial")
        raise ValueError("cannot safely retry")

    runtime.register_tool(
        ToolSpec(name="unsafe_to_retry", idempotent=False),
        fail_once,
    )
    runtime.register_tool(
        ToolSpec(name="recover", idempotent=True),
        lambda _payload: attempts.append("recovery") or {"recovered": True},
    )
    goal = (
        '{"tool":"unsafe_to_retry","input":{},'
        '"recovery_steps":[{"tool":"recover","input":{}}]}'
    )
    run = runtime.create_run("tenant-a", goal)
    result = asyncio.run(runtime.execute(run.run_id, "tenant-a"))
    assert result["status"] == "REPLANNING"
    assert attempts == ["initial"]

    result = asyncio.run(runtime.resume(run.run_id, "tenant-a"))
    assert result["status"] == "SUCCEEDED"
    assert attempts == ["initial", "recovery"]
    assert any(
        item.kind == "replan"
        for item in runtime.list_evidence(run.run_id, "tenant-a")
    )


def test_persisted_inputs_redact_secret_fields(tmp_path):
    runtime = make_runtime(tmp_path / "redaction.db")
    runtime.register_tool(
        ToolSpec(name="inspect", idempotent=True),
        lambda payload: {"ok": payload["api_key"] == "[REDACTED]"},
    )
    goal = '{"tool":"inspect","input":{"api_key":"never-persist-this"}}'
    run = runtime.create_run("tenant-a", goal)
    result = asyncio.run(runtime.execute(run.run_id, "tenant-a"))
    assert result["status"] == "SUCCEEDED"
    with runtime.store.sessions() as session:
        step = session.scalar(select(AgentRunRow).where(AgentRunRow.run_id == run.run_id))
        assert "never-persist-this" not in step.plan_json["steps"][0]["input"]["api_key"]
        evidence_text = repr(runtime.list_evidence(run.run_id, "tenant-a"))
        assert "never-persist-this" not in evidence_text


def test_resume_recovers_interrupted_idempotent_step(tmp_path):
    runtime = make_runtime(tmp_path / "interrupted.db")
    calls = []
    runtime.register_tool(
        ToolSpec(name="safe_retry", idempotent=True),
        lambda _payload: calls.append("called") or {"ok": True},
    )
    run = runtime.create_run("tenant-a", '{"tool":"safe_retry","input":{}}')
    assert asyncio.run(runtime.execute(run.run_id, "tenant-a"))["status"] == "SUCCEEDED"
    with runtime.store.sessions() as session:
        row = session.get(AgentRunRow, run.run_id)
        row.status = "RUNNING"
        step = session.scalar(
            select(PlanStepRow).where(PlanStepRow.run_id == run.run_id)
        )
        step.status = "RUNNING"
        session.commit()

    resumed = asyncio.run(runtime.resume(run.run_id, "tenant-a"))
    assert resumed["status"] == "SUCCEEDED"
    assert len(calls) == 2
    assert any(
        item.kind == "interrupted_execution"
        for item in runtime.list_evidence(run.run_id, "tenant-a")
    )
