"""Celery task registration for durable agent-run execution."""
from agentic.deployment import (
    create_configured_agent_runtime,
    validate_worker_configuration,
)
from agentic.worker import AgentWorker, register_celery_agent_worker

runtime = create_configured_agent_runtime()
validate_worker_configuration(runtime)
from aegis_workers.worker import celery_app

runtime.store.initialize()
register_celery_agent_worker(celery_app, AgentWorker(runtime))
