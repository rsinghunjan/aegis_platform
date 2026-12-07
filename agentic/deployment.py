"""Shared runtime construction for the production API and Celery worker."""
from __future__ import annotations

import importlib
import os
from urllib.parse import parse_qs, urlsplit

from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError

from agentic.environment import is_production
from agentic.runtime import AgentRuntime


def _require_secure_database(name: str, url: str) -> None:
    try:
        parsed = make_url(url)
    except ArgumentError as exc:
        raise RuntimeError(f"{name} must be a PostgreSQL URL") from exc
    sslmode = parsed.query.get("sslmode") or os.getenv("PGSSLMODE", "")
    if parsed.get_backend_name() != "postgresql" or not parsed.host:
        raise RuntimeError(f"{name} must be a PostgreSQL URL")
    if sslmode != "verify-full":
        raise RuntimeError(f"{name} must use sslmode=verify-full")


def validate_production_worker_configuration(database_url: str) -> None:
    if not is_production():
        return
    _require_secure_database("agent database", database_url)
    try:
        broker = urlsplit(os.getenv("CELERY_BROKER_URL") or os.getenv("AEGIS_BROKER_URL", ""))
    except ValueError as exc:
        raise RuntimeError("production agent broker must use rediss or amqps") from exc
    if broker.scheme not in {"rediss", "amqps"} or not broker.hostname:
        raise RuntimeError("production agent broker must use rediss or amqps")
    if broker.scheme == "rediss" and parse_qs(broker.query).get("ssl_cert_reqs") != ["required"]:
        raise RuntimeError("production Redis broker must verify its TLS certificate")
    try:
        backend = urlsplit(os.getenv("CELERY_RESULT_BACKEND", ""))
    except ValueError as exc:
        raise RuntimeError("production Celery result backend is invalid") from exc
    if not backend.scheme:
        raise RuntimeError("CELERY_RESULT_BACKEND is required in production")
    if backend.scheme in {"memory", "cache+memory", "file", "filesystem", "db+sqlite"}:
        raise RuntimeError("production Celery result backend must not be local or in-memory")
    if backend.scheme == "redis" or (
        backend.scheme == "rediss"
        and (not backend.hostname or parse_qs(backend.query).get("ssl_cert_reqs") != ["required"])
    ):
        raise RuntimeError("production Redis result backend must verify its TLS certificate")
    if not os.getenv("AEGIS_AGENT_QUEUE", "").strip():
        raise RuntimeError("AEGIS_AGENT_QUEUE is required in production")
    if os.getenv("AEGIS_AUTO_MIGRATE", "false").strip().lower() == "true":
        raise RuntimeError("automatic database migration is disabled in production")
    if os.getenv("AEGIS_ALLOW_DEV_PROVIDERS", "").strip().lower() in {"1", "true", "yes", "on"}:
        raise RuntimeError("development AI providers are not allowed in production")


def validate_production_api_configuration(
    database_url: str, ai_database_url: str, core_database_url: str, *,
    dispatcher: object, auto_dispatcher: bool,
) -> None:
    if not is_production():
        return
    _require_secure_database("agent database", database_url)
    _require_secure_database("AI database", ai_database_url)
    _require_secure_database("AI core database", core_database_url)
    memory_url = os.getenv("AEGIS_MEMORY_DATABASE_URL")
    if memory_url:
        _require_secure_database("AEGIS_MEMORY_DATABASE_URL", memory_url)
    if not callable(getattr(dispatcher, "dispatch", dispatcher)):
        raise RuntimeError("production requires an agent execution dispatcher")
    if os.getenv("AEGIS_ALLOW_DEV_PROVIDERS", "").strip().lower() in {"1", "true", "yes", "on"}:
        raise RuntimeError("development AI providers are not allowed in production")
    if os.getenv("AEGIS_AUTO_MIGRATE", "false").strip().lower() == "true":
        raise RuntimeError("automatic database migration is disabled in production")
    if auto_dispatcher:
        validate_production_worker_configuration(database_url)


def require_postgresql(database_url: str | None, setting: str) -> None:
    try:
        backend = make_url(database_url or "").get_backend_name()
    except ArgumentError:
        raise RuntimeError(f"production requires a PostgreSQL {setting}") from None
    if backend != "postgresql":
        raise RuntimeError(f"production requires a PostgreSQL {setting}")


def validate_worker_configuration(runtime: AgentRuntime) -> None:
    if not is_production():
        return
    require_postgresql(runtime.store.database_url, "agent database")
    if not os.getenv("CELERY_BROKER_URL", "").strip():
        raise RuntimeError("production agent worker requires CELERY_BROKER_URL")
    if not os.getenv("AEGIS_AGENT_QUEUE", "").strip():
        raise RuntimeError("production agent worker requires AEGIS_AGENT_QUEUE")
    validate_production_worker_configuration(runtime.store.database_url)


def create_configured_agent_runtime() -> AgentRuntime:
    runtime = AgentRuntime()
    module_name = os.getenv("AEGIS_AGENT_TOOL_MODULE", "").strip()
    if not module_name:
        return runtime

    module = importlib.import_module(module_name)
    configure_runtime = getattr(module, "configure_agent_runtime", None)
    if not callable(configure_runtime):
        raise RuntimeError(
            f"{module_name} must expose configure_agent_runtime(runtime)"
        )
    configure_runtime(runtime)
    return runtime
