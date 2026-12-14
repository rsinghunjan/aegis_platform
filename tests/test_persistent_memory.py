import pytest
from sqlalchemy import create_engine, inspect

from api.memory import ConversationMemory, PersistentConversationMemory


def test_conversation_memory_compatibility_is_bounded():
    memory = ConversationMemory(capacity=2)
    memory.add({"role": "user", "content": "one"})
    memory.add({"role": "assistant", "content": "two"})
    memory.add({"role": "user", "content": "three"})
    assert "one" not in memory.get_conversation()
    assert "three" in memory.get_conversation()


def test_persistent_memory_is_tenant_scoped_and_compacted(tmp_path):
    database_url = f"sqlite:///{tmp_path / 'memory.db'}"
    memory = PersistentConversationMemory(
        "session-1", "tenant-a", capacity=2, database_url=database_url
    )
    memory.add({"role": "user", "content": "first"})
    memory.add({"role": "assistant", "content": "second"})
    memory.add({"role": "user", "content": "third"})

    messages = memory.get_messages()
    assert len(messages) <= 2
    assert "third" in memory.get_conversation(max_chars=100)
    assert "first" in memory.get_conversation(max_chars=100)
    with pytest.raises(PermissionError):
        memory.get_messages(tenant_id="tenant-b")

    other_tenant = PersistentConversationMemory(
        "session-1", "tenant-b", database_url=database_url
    )
    assert other_tenant.get_messages() == []


def test_optional_retrieval_hook_is_scoped_to_tenant_and_session(tmp_path):
    memory = PersistentConversationMemory(
        "session-a",
        "tenant-a",
        database_url=f"sqlite:///{tmp_path / 'hook.db'}",
        retrieval_hook=lambda _query, tenant, session, _limit: [
            {
                "tenant_id": tenant,
                "session_id": session,
                "content": "relevant",
            }
        ],
    )
    assert memory.retrieve("search") == [
        {
            "tenant_id": "tenant-a",
            "session_id": "session-a",
            "content": "relevant",
        }
    ]
    memory.retrieval_hook = lambda *_args: [
        {"tenant_id": "tenant-b", "session_id": "session-a"}
    ]
    with pytest.raises(PermissionError):
        memory.retrieve("cross-tenant")


def test_production_memory_requires_migrations_without_upgrading(tmp_path, monkeypatch):
    database_url = f"sqlite:///{tmp_path / 'memory.db'}"
    for key in ("AEGIS_ENV", "ENVIRONMENT", "ENV", "AEGIS_PRODUCTION"):
        monkeypatch.delenv(key, raising=False)
    memory = PersistentConversationMemory("session", "tenant", database_url=database_url)
    memory.add({"content": "preserved"})
    memory.engine.dispose()

    monkeypatch.setenv("AEGIS_ENV", "production")
    monkeypatch.setattr(
        "api.memory.upgrade_database",
        lambda *_: pytest.fail("production must not upgrade the memory schema"),
    )
    restored = PersistentConversationMemory("session", "tenant", database_url=database_url)
    assert "preserved" in restored.get_conversation()
    restored.engine.dispose()

    empty_url = f"sqlite:///{tmp_path / 'empty.db'}"
    with pytest.raises(RuntimeError, match="migrations must be applied"):
        PersistentConversationMemory("session", "tenant", database_url=empty_url)
    engine = create_engine(empty_url)
    try:
        assert inspect(engine).get_table_names() == []
    finally:
        engine.dispose()
