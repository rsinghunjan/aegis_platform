from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

from agentic.runtime import AgentRuntime, AgentStore
from production import create_app
from services.ai_storage import AIDataStore
from services.ai_workflow import AIWorkflow
from services.embeddings import LocalHashEmbeddingProvider
from services.incident_evidence import (
    IncidentEvidenceCollector,
    IncidentEvidenceError,
    IncidentEvidenceScope,
)


def scope(namespace="team-a"):
    return IncidentEvidenceScope(
        namespace=namespace,
        prometheus_url="https://prometheus.example",
        loki_url="https://loki.example",
        kubernetes_url="https://kubernetes.example",
        prometheus_token="prom-token",
        loki_token="loki-token",
        kubernetes_token="kube-token",
    )


def responses(namespace="team-a"):
    def get(_origin, path, params, _token):
        if path == "/api/v1/query":
            is_alert = params["query"].startswith("ALERTS")
            return {
                "status": "success",
                "data": {"resultType": "vector", "result": [{
                    "metric": {"namespace": namespace, "alertname": "HighErrorRate", "job": "api"},
                    "value": [1735689601 if is_alert else 1735689603, "1"],
                }]},
            }
        if path == "/loki/api/v1/query_range":
            return {
                "status": "success", "data": {"resultType": "streams", "result": [{
                    "stream": {"namespace": namespace},
                    "values": [["1735689602000000000", "database unavailable"]],
                }]},
            }
        return {
            "metadata": {},
            "items": [{
                "metadata": {"namespace": namespace, "name": "api", "creationTimestamp": "2025-01-01T00:00:00Z"},
                "status": {"conditions": [{"lastUpdateTime": "2025-01-01T00:00:04Z"}]},
            }],
        }
    return get


def collector(get=None):
    return IncidentEvidenceCollector(
        {"a": scope()}.__getitem__,
        get_json=get or responses(),
        clock=lambda: datetime(2025, 1, 1, 0, 5, tzinfo=timezone.utc),
    )


def test_snapshot_queries_only_trusted_namespace_and_orders_evidence():
    calls = []

    def get(origin, path, params, token):
        calls.append((origin, path, params, token))
        return responses()(origin, path, params, token)

    result = collector(get).collect("a")
    assert [event["kind"] for event in result["events"]] == [
        "alert", "log", "metric", "deployment",
    ]
    assert result["events"][1]["summary"] == "database unavailable"
    assert result["truncated"] is False
    assert all("team-a" in call[2]["query"] for call in calls[:3])
    assert calls[3][1] == "/apis/apps/v1/namespaces/team-a/deployments"
    assert "token" not in str(result)


@pytest.mark.parametrize("source", ["prometheus", "loki", "kubernetes"])
def test_snapshot_rejects_out_of_scope_backend_results(source):
    good, bad = responses(), responses("team-b")

    def get(origin, path, params, token):
        selected = (
            (source == "prometheus" and path == "/api/v1/query")
            or (source == "loki" and path == "/loki/api/v1/query_range")
            or (source == "kubernetes" and path.endswith("/deployments"))
        )
        return (bad if selected else good)(origin, path, params, token)

    with pytest.raises(IncidentEvidenceError, match="out-of-scope"):
        collector(get).collect("a")


def test_snapshot_requires_trusted_scope_and_https():
    with pytest.raises(IncidentEvidenceError, match="not configured"):
        collector().collect("other")
    with pytest.raises(ValueError, match="HTTPS origins"):
        IncidentEvidenceScope(
            "team-a", "http://prometheus.example", "https://loki.example",
            "https://kube.example", "p", "l", "k",
        )
    with pytest.raises(ValueError, match="namespace"):
        scope('team-a"} or vector(1)')
    assert "prom-token" not in repr(scope())


def test_snapshot_rejects_malformed_backend_data():
    def get(origin, path, params, token):
        if path.endswith("/deployments"):
            return {"items": [{"metadata": []}]}
        return responses()(origin, path, params, token)

    with pytest.raises(IncidentEvidenceError, match="Kubernetes"):
        collector(get).collect("a")


def test_evidence_api_authorizes_before_collection_and_fails_closed(tmp_path):
    called = []

    class Evidence:
        def collect(self, tenant_id):
            called.append(tenant_id)
            return collector().collect(tenant_id)

    runtime = AgentRuntime(store=AgentStore(f"sqlite:///{tmp_path / 'agent.db'}"))
    workflow = AIWorkflow(
        embedding_provider=LocalHashEmbeddingProvider(dimensions=64),
        data_store=AIDataStore(f"sqlite:///{tmp_path / 'ai.db'}"),
    )
    app = create_app(
        runtime,
        tenant_authorizer=lambda request, _tenant, action, _actor: (
            request.headers.get("allow") == "yes"
            and action != request.headers.get("deny")
        ),
        ai_workflow=workflow,
        incident_evidence_collector=Evidence(),
    )
    with TestClient(app) as client:
        assert client.get("/operator/ai/incidents/evidence?tenant_id=a").status_code == 403
        assert client.get(
            "/operator/ai/incidents/evidence?tenant_id=a",
            headers={"allow": "yes", "deny": "incident_telemetry_read"},
        ).status_code == 403
        assert called == []
        result = client.get(
            "/operator/ai/incidents/evidence?tenant_id=a", headers={"allow": "yes"}
        )
        assert result.status_code == 200
        assert result.headers["cache-control"] == "no-store"
        assert len(result.json()["events"]) == 4
        assert client.get(
            "/operator/ai/incidents/evidence?tenant_id=b", headers={"allow": "yes"}
        ).status_code == 503
