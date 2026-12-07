"""Shared runtime construction for the production API and Celery worker."""
from __future__ import annotations

import importlib
import os
from urllib.parse import parse_qs, urlsplit

from agentic.environment import is_production
from agentic.runtime import AgentRuntime
from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError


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
    database_url: str, *, authorizer: object, principal_resolver: object,
    dispatcher: object, auto_dispatcher: bool,
) -> None:
    if not is_production():
        return
    _require_secure_database("agent database", database_url)
    _require_secure_database("AI database", os.getenv("AEGIS_AI_DATABASE_URL", ""))
    for name in ("AEGIS_AI_CORE_DATABASE_URL", "AEGIS_MEMORY_DATABASE_URL"):
        if os.getenv(name):
            _require_secure_database(name, os.environ[name])
    if not callable(authorizer) or not callable(principal_resolver):
        raise RuntimeError("production requires trusted identity and tenant authorization")
    if not callable(getattr(dispatcher, "dispatch", dispatcher)):
        raise RuntimeError("production requires an agent execution dispatcher")
    if os.getenv("AEGIS_ALLOW_DEV_PROVIDERS", "").strip().lower() in {"1", "true", "yes", "on"}:
        raise RuntimeError("development AI providers are not allowed in production")
    if os.getenv("AEGIS_AUTO_MIGRATE", "false").strip().lower() == "true":
        raise RuntimeError("automatic database migration is disabled in production")
    if auto_dispatcher:
        validate_production_worker_configuration(database_url)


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
