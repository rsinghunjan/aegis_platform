"""Opt-in test for a disposable PostgreSQL database and its restored copy."""

import asyncio
import os

import pytest
from sqlalchemy import inspect, select

from aegis_db.migrations import verify_database_schema
from agentic.runtime import (
    AgentRunRow,
    AgentRuntime,
    AgentRuntimeError,
    AgentStore,
    DeterministicJSONPlanner,
    ToolSpec,
)
from api.memory import PersistentConversationMemory
from services.ai_storage import AIDataStore, _embedding_dimensions


DATABASE_URL = os.getenv("AEGIS_TEST_POSTGRES_FOUNDATION_URL")
pytestmark = pytest.mark.skipif(
    not DATABASE_URL, reason="disposable PostgreSQL foundation database not configured"
)

TENANT = "foundation-restore-tenant-a"
OTHER_TENANT = "foundation-restore-tenant-b"
DOCUMENT_ID = "00000000-0000-4000-8000-000000000001"
RUN_KEY = "foundation-restore-run"
DOCUMENT = "Tenant A's incident response runbook."
VECTOR = [1.0] + [0.0] * (_embedding_dimensions() - 1)


def test_postgres_state_survives_restore_and_remains_tenant_scoped(monkeypatch):
    phase = os.environ["AEGIS_TEST_POSTGRES_FOUNDATION_PHASE"]
    if phase not in {"seed", "verify"}:
        raise ValueError("foundation test phase must be seed or verify")

    store = AgentStore(DATABASE_URL)
    runtime = AgentRuntime(store=store, planner=DeterministicJSONPlanner())
    knowledge = AIDataStore(DATABASE_URL)
    try:
        if phase == "seed":
            runtime.register_tool(
                ToolSpec(name="foundation_restore_echo", idempotent=True),
                lambda payload: {"ok": payload["ok"]},
            )
            run = runtime.create_run(
                TENANT,
                '{"tool":"foundation_restore_echo","input":{"ok":true}}',
                idempotency_key=RUN_KEY,
            )
            assert asyncio.run(runtime.execute(run.run_id, TENANT))["status"] == "SUCCEEDED"
            knowledge.ingest_document(
                TENANT, DOCUMENT_ID, len(DOCUMENT), 10, 1000, 10, [DOCUMENT], [VECTOR]
            )
            memory = PersistentConversationMemory(
                "restore-session", TENANT, database_url=DATABASE_URL
            )
            try:
                memory.add({"role": "user", "content": "Persisted incident context"})
            finally:
                memory.engine.dispose()

        verify_database_schema(DATABASE_URL)
        store.initialize()
        knowledge.initialize()
        assert "ix_ai_knowledge_chunks_embedding" in {
            index["name"] for index in inspect(knowledge.engine).get_indexes("ai_knowledge_chunks")
        }
        with store.sessions() as session:
            run = session.scalar(
                select(AgentRunRow).where(
                    AgentRunRow.tenant_id == TENANT,
                    AgentRunRow.idempotency_key == RUN_KEY,
                )
            )
            assert run is not None
            run_id = run.run_id
        assert runtime.get_run(run_id, TENANT).status == "SUCCEEDED"
        assert runtime.verify_evidence_chain(run_id, TENANT)["valid"] is True
        with pytest.raises(AgentRuntimeError, match="not found"):
            runtime.get_run(run_id, OTHER_TENANT)

        results = knowledge.vector_store(TENANT).query(VECTOR)
        assert [(record.text, record.metadata["document_id"]) for record, _ in results] == [
            (DOCUMENT, DOCUMENT_ID)
        ]
        assert knowledge.vector_store(OTHER_TENANT).query(VECTOR) == []
        monkeypatch.setenv("AEGIS_ENV", "production")
        memory = PersistentConversationMemory(
            "restore-session", TENANT, database_url=DATABASE_URL
        )
        other_memory = PersistentConversationMemory(
            "restore-session", OTHER_TENANT, database_url=DATABASE_URL
        )
        try:
            assert "Persisted incident context" in memory.get_conversation()
            assert other_memory.get_messages() == []
        finally:
            memory.engine.dispose()
            other_memory.engine.dispose()
    finally:
        store.engine.dispose()
        knowledge.engine.dispose()
