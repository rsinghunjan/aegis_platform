from dataclasses import replace
from datetime import datetime, timedelta, timezone
import io
import json
from urllib.parse import parse_qs, urlsplit

import pytest

from services.model_canary_evidence import (
    CanaryEvidenceError,
    CanaryMetric,
    CanaryPolicy,
    PrometheusClient,
    evaluate_canary,
)


NOW = datetime(2026, 12, 8, 12, 0, tzinfo=timezone.utc)


def policy():
    return CanaryPolicy(
        tenant_id="tenant-a",
        model_name="incident-priority",
        namespace="tenant-a",
        minimum_duration_seconds=900,
        minimum_requests=200,
        requests_query='requests{namespace=$NAMESPACE,revision=$REVISION}',
        metrics=(
            CanaryMetric(
                "error_rate", 'errors{namespace=$NAMESPACE,revision=$REVISION}',
                "maximum", "0.005",
            ),
        ),
    )


class Source:
    def __init__(self, value="0.004", requests="200", namespace="tenant-a", revision="model-0002"):
        self.value = value
        self.requests = requests
        self.namespace = namespace
        self.revision = revision
        self.expressions = []

    def query(self, expression, *, at):
        self.expressions.append(expression)
        return {
            "status": "success",
            "data": {
                "resultType": "vector",
                "result": [{
                    "metric": {"namespace": self.namespace, "revision": self.revision},
                    "value": [at.timestamp(), self.requests if expression.startswith("requests") else self.value],
                }],
            },
        }


def evaluate(source, **kwargs):
    args = {
        "policy": policy(), "tenant_id": "tenant-a", "model_name": "incident-priority",
        "revision": "model-0002", "started_at": NOW - timedelta(minutes=15), "now": NOW,
    }
    return evaluate_canary(source, **{**args, **kwargs})


def test_passing_evidence_is_revision_scoped_and_review_hash_binds_policy_and_values():
    source = Source()
    snapshot = evaluate(source)
    assert snapshot["requests"] == "200"
    assert snapshot["metrics"][0]["value"] == "0.004"
    assert source.expressions == [
        'requests{namespace="tenant-a",revision="model-0002"}',
        'errors{namespace="tenant-a",revision="model-0002"}',
    ]
    assert snapshot["review_sha256"] == evaluate(Source())["review_sha256"]
    assert snapshot["review_sha256"] != evaluate(Source(value="0.003"))["review_sha256"]
    changed = replace(policy(), minimum_requests=199)
    assert snapshot["review_sha256"] != evaluate(Source(), policy=changed)["review_sha256"]


@pytest.mark.parametrize(
    ("source", "message"),
    [
        (Source(requests="199"), "request count"),
        (Source(value="0.006"), "failed policy"),
        (Source(value="NaN"), "finite decimal"),
        (Source(namespace="tenant-b"), "not scoped"),
        (Source(revision="model-0001"), "not scoped"),
    ],
)
def test_canary_rejects_insufficient_failing_or_wrong_revision_evidence(source, message):
    with pytest.raises(CanaryEvidenceError, match=message):
        evaluate(source)


def test_canary_rejects_incomplete_window_and_wrong_tenant():
    with pytest.raises(CanaryEvidenceError, match="window"):
        evaluate(Source(), started_at=NOW - timedelta(seconds=899))
    with pytest.raises(CanaryEvidenceError, match="trusted policy"):
        evaluate(Source(), tenant_id="tenant-b")


@pytest.mark.parametrize("shape", ["empty", "ambiguous", "warning", "stale"])
def test_canary_rejects_missing_ambiguous_warned_or_wrong_time_results(shape):
    class BadSource(Source):
        def query(self, expression, *, at):
            result = super().query(expression, at=at)
            samples = result["data"]["result"]
            if shape == "empty":
                samples.clear()
            elif shape == "ambiguous":
                samples.append(samples[0])
            elif shape == "warning":
                result["warnings"] = ["partial results"]
            else:
                samples[0]["value"][0] -= 10
            return result

    with pytest.raises(CanaryEvidenceError):
        evaluate(BadSource())


def test_policy_requires_explicit_revision_and_namespace_query_scopes():
    with pytest.raises(CanaryEvidenceError, match="metric policy"):
        CanaryMetric("error_rate", "errors", "maximum", "0.01")
    with pytest.raises(CanaryEvidenceError, match="canary policy"):
        replace(policy(), requests_query="requests")


@pytest.mark.parametrize("url", [
    "http://prometheus.example", "https://user:password@prometheus.example",
    "https://prometheus.example?query=foo", "https://prometheus.example#fragment",
])
def test_prometheus_source_requires_trusted_https_without_url_credentials(url):
    with pytest.raises(CanaryEvidenceError, match="configuration"):
        PrometheusClient(url)


def test_prometheus_client_encodes_query_and_time_and_rejects_bad_json():
    class Opener:
        def __init__(self, body):
            self.body = body

        def open(self, request, timeout):
            parsed = urlsplit(request.full_url)
            assert parsed.path == "/prometheus/api/v1/query"
            assert parse_qs(parsed.query) == {
                "query": ['requests{namespace="tenant-a",revision="model-0002"}'],
                "time": [str(NOW.timestamp())],
            }
            assert timeout == 10
            return io.BytesIO(self.body)

    client = PrometheusClient("https://prometheus.example/prometheus")
    client._opener = Opener(json.dumps({"status": "success"}).encode())
    query = 'requests{namespace="tenant-a",revision="model-0002"}'
    assert client.query(query, at=NOW) == {"status": "success"}
    client._opener = Opener(b"{invalid")
    with pytest.raises(CanaryEvidenceError, match="query failed"):
        client.query(query, at=NOW)
