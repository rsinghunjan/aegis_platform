"""Shared runtime construction for the production API and Celery worker."""
from __future__ import annotations

import importlib
import os

from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError

from agentic.runtime import AgentRuntime


def is_production() -> bool:
    return any(
        os.getenv(name, "").strip().lower() in {"prod", "production"}
        for name in ("AEGIS_ENV", "ENVIRONMENT", "ENV")
    ) or os.getenv("AEGIS_PRODUCTION", "").strip().lower() in {"1", "true", "yes"}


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
