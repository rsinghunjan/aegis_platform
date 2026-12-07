import pytest

from agentic.deployment import (
    validate_production_api_configuration,
    validate_production_worker_configuration,
)
from agentic.runtime import AgentStore


POSTGRES = "postgresql+psycopg2://user:password@db.example/aegis?sslmode=verify-full"


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("AEGIS_ENV", "prod"),
        ("ENVIRONMENT", "production"),
        ("ENV", "prod"),
        ("AEGIS_PRODUCTION", "true"),
    ],
)
def test_production_aliases_enable_guards(monkeypatch, name, value):
    for key in ("AEGIS_ENV", "ENVIRONMENT", "ENV", "AEGIS_PRODUCTION"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv(name, value)
    with pytest.raises(RuntimeError, match="agent database"):
        validate_api("sqlite:///local.db")


def test_conflicting_environment_values_do_not_disable_guards(monkeypatch):
    monkeypatch.setenv("AEGIS_ENV", "development")
    monkeypatch.setenv("ENVIRONMENT", "production")
    with pytest.raises(RuntimeError, match="agent database"):
        validate_api("sqlite:///local.db")


@pytest.fixture
def production_environment(monkeypatch):
    for key in ("ENVIRONMENT", "ENV", "AEGIS_PRODUCTION"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("AEGIS_ENV", "production")
    monkeypatch.setenv("AEGIS_AI_DATABASE_URL", POSTGRES)
    monkeypatch.setenv("CELERY_BROKER_URL", "rediss://broker.example/0?ssl_cert_reqs=required")
    monkeypatch.setenv("CELERY_RESULT_BACKEND", "rediss://broker.example/1?ssl_cert_reqs=required")
    monkeypatch.setenv("AEGIS_AGENT_QUEUE", "aegis-agent")
    monkeypatch.delenv("AEGIS_ALLOW_DEV_PROVIDERS", raising=False)
    monkeypatch.delenv("AEGIS_AUTO_MIGRATE", raising=False)
    monkeypatch.delenv("PGSSLMODE", raising=False)


def validate_api(database_url=POSTGRES, **overrides):
    options = {
        "authorizer": lambda *_: True,
        "principal_resolver": lambda *_: {},
        "dispatcher": lambda *_: "queued",
        "auto_dispatcher": True,
    }
    options.update(overrides)
    validate_production_api_configuration(database_url, **options)


def test_production_configuration_accepts_secure_settings(production_environment):
    validate_api()
    validate_production_worker_configuration(POSTGRES)


@pytest.mark.parametrize(
    ("name", "value", "error"),
    [
        ("AEGIS_AI_DATABASE_URL", "sqlite:///local.db", "AI database"),
        ("AEGIS_AI_DATABASE_URL", "postgresql://db/aegis", "sslmode"),
        ("CELERY_BROKER_URL", "redis://broker/0", "broker"),
        ("CELERY_BROKER_URL", "rediss://broker/0", "certificate"),
        ("CELERY_RESULT_BACKEND", "redis://broker/1", "result backend"),
        ("CELERY_RESULT_BACKEND", "cache+memory://", "result backend"),
        ("AEGIS_AGENT_QUEUE", "", "AEGIS_AGENT_QUEUE"),
        ("AEGIS_ALLOW_DEV_PROVIDERS", "true", "development AI providers"),
        ("AEGIS_AUTO_MIGRATE", "true", "automatic database migration"),
    ],
)
def test_production_configuration_rejects_unsafe_settings(
    production_environment, monkeypatch, name, value, error
):
    monkeypatch.setenv(name, value)
    with pytest.raises(RuntimeError, match=error):
        validate_api()


def test_production_requires_identity_dispatcher_and_secure_agent_database(production_environment):
    for options in (
        {"authorizer": None}, {"principal_resolver": None}, {"dispatcher": None},
        {"dispatcher": object()},
    ):
        with pytest.raises(RuntimeError):
            validate_api(**options)
    with pytest.raises(RuntimeError, match="agent database"):
        validate_api("sqlite:///local.db")


def test_production_requires_existing_migrations_without_upgrading(tmp_path, monkeypatch):
    database = f"sqlite:///{tmp_path / 'agent.db'}"
    for key in ("AEGIS_ENV", "ENVIRONMENT", "ENV", "AEGIS_PRODUCTION"):
        monkeypatch.delenv(key, raising=False)
    AgentStore(database).initialize()
    monkeypatch.setenv("AEGIS_ENV", "production")
    monkeypatch.setattr(
        "agentic.runtime.upgrade_database",
        lambda *_: pytest.fail("production must not upgrade the schema"),
    )
    AgentStore(database).initialize()
    with pytest.raises(RuntimeError, match="migrations must be applied"):
        AgentStore(f"sqlite:///{tmp_path / 'empty.db'}").initialize()


def test_production_route_enforces_oidc_action_scope(production_environment, monkeypatch):
    from fastapi.testclient import TestClient

    from agentic.identity import OIDCTenantIdentity
    from agentic.runtime import AgentRuntime
    from production import create_app

    monkeypatch.setenv("OIDC_JWKS_URI", "https://id.example/jwks")
    monkeypatch.setenv("OIDC_ISSUER", "https://id.example")
    monkeypatch.setenv("OIDC_AUDIENCE", "aegis")
    monkeypatch.setenv("AEGIS_LLM_PLANNER_ENABLED", "false")
    monkeypatch.setattr(
        OIDCTenantIdentity, "_claims",
        lambda _self, request: {
            "sub": "operator", "tenant_id": "a",
            "scope": request.headers.get("x-test-scope", ""),
        },
    )
    runtime = AgentRuntime(store=AgentStore(POSTGRES))
    app = create_app(runtime, ai_workflow=object())
    client = TestClient(app)
    endpoint = "/operator/governance/status?tenant_id=a"
    assert client.get(endpoint).status_code == 403
    assert client.get(endpoint, headers={"x-test-scope": "aegis:read"}).status_code == 403
    assert client.get(endpoint, headers={"x-test-scope": "aegis:operator_read"}).status_code == 200
    assert client.get(
        "/operator/governance/status?tenant_id=b",
        headers={"x-test-scope": "aegis:operator_read"},
    ).status_code == 403
    client.close()


def test_production_rejects_empty_trusted_principal(production_environment, monkeypatch):
    from fastapi.testclient import TestClient

    from agentic.runtime import AgentRuntime
    from production import create_app

    monkeypatch.setenv("AEGIS_LLM_PLANNER_ENABLED", "false")
    runtime = AgentRuntime(store=AgentStore(POSTGRES))
    app = create_app(
        runtime, tenant_authorizer=lambda *_: True,
        principal_resolver=lambda *_: {},
        execution_dispatcher=lambda *_: "queued",
        ai_workflow=object(),
    )
    client = TestClient(app)
    assert client.get("/operator/governance/status?tenant_id=a").status_code == 503
    client.close()
