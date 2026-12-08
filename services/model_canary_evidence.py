"""Evaluate revision-scoped Prometheus evidence without authorizing a rollout."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from typing import Any, Protocol
from urllib.parse import urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
from urllib.error import HTTPError, URLError


_NAME = re.compile(r"[a-zA-Z][a-zA-Z0-9_]{0,127}")
_LABEL = re.compile(r"[a-z0-9](?:[-a-z0-9]*[a-z0-9])?")
_MAX_RESPONSE_BYTES = 1024 * 1024


class CanaryEvidenceError(ValueError):
    pass


def _decimal(value: Any) -> Decimal:
    if not isinstance(value, str) or not value or len(value) > 128:
        raise CanaryEvidenceError("metric must be a finite decimal string")
    try:
        result = Decimal(value)
    except InvalidOperation as exc:
        raise CanaryEvidenceError("metric must be a finite decimal string") from exc
    if not result.is_finite():
        raise CanaryEvidenceError("metric must be a finite decimal string")
    return result


@dataclass(frozen=True)
class CanaryMetric:
    name: str
    query: str
    direction: str
    threshold: str

    def __post_init__(self) -> None:
        if (
            not isinstance(self.name, str) or not _NAME.fullmatch(self.name)
            or not isinstance(self.query, str) or not self.query.strip() or len(self.query) > 4096
            or "$NAMESPACE" not in self.query or "$REVISION" not in self.query
            or self.direction not in ("minimum", "maximum")
        ):
            raise CanaryEvidenceError("invalid canary metric policy")
        _decimal(self.threshold)


@dataclass(frozen=True)
class CanaryPolicy:
    tenant_id: str
    model_name: str
    namespace: str
    minimum_duration_seconds: int
    minimum_requests: int
    requests_query: str
    metrics: tuple[CanaryMetric, ...]

    def __post_init__(self) -> None:
        if (
            not isinstance(self.tenant_id, str) or not self.tenant_id.strip()
            or not isinstance(self.model_name, str) or not self.model_name.strip()
            or not isinstance(self.namespace, str) or len(self.namespace) > 63
            or not _LABEL.fullmatch(self.namespace)
            or type(self.minimum_duration_seconds) is not int
            or not 1 <= self.minimum_duration_seconds <= 86400
            or type(self.minimum_requests) is not int or self.minimum_requests < 1
            or not isinstance(self.requests_query, str) or len(self.requests_query) > 4096
            or "$NAMESPACE" not in self.requests_query or "$REVISION" not in self.requests_query
            or not isinstance(self.metrics, tuple) or not self.metrics
            or any(not isinstance(metric, CanaryMetric) for metric in self.metrics)
            or len({metric.name for metric in self.metrics}) != len(self.metrics)
        ):
            raise CanaryEvidenceError("invalid canary policy")


class PrometheusQuery(Protocol):
    def query(self, expression: str, *, at: datetime) -> Any:
        ...


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class PrometheusClient:
    """Query a trusted HTTPS Prometheus endpoint with normal TLS verification."""

    def __init__(self, base_url: str, *, headers: dict[str, str] | None = None, timeout: int = 10):
        parsed = urlsplit(base_url)
        if (
            parsed.scheme != "https" or not parsed.hostname
            or parsed.username or parsed.password or parsed.query or parsed.fragment
            or type(timeout) is not int or not 1 <= timeout <= 60
        ):
            raise CanaryEvidenceError("invalid trusted Prometheus configuration")
        self._url = base_url.rstrip("/") + "/api/v1/query"
        self._headers = dict(headers or {})
        self._timeout = timeout
        self._opener = build_opener(_NoRedirect())

    def query(self, expression: str, *, at: datetime) -> Any:
        url = self._url + "?" + urlencode({"query": expression, "time": at.timestamp()})
        try:
            with self._opener.open(
                Request(url, headers=self._headers), timeout=self._timeout,
            ) as response:
                body = response.read(_MAX_RESPONSE_BYTES + 1)
            if len(body) > _MAX_RESPONSE_BYTES:
                raise CanaryEvidenceError("Prometheus response exceeds size limit")
            return json.loads(body)
        except CanaryEvidenceError:
            raise
        except (HTTPError, URLError, OSError, UnicodeDecodeError, ValueError, RecursionError) as exc:
            raise CanaryEvidenceError("Prometheus query failed") from exc


def _query_value(
    source: PrometheusQuery, query: str, *, namespace: str, revision: str, at: datetime,
) -> Decimal:
    expression = query.replace("$NAMESPACE", json.dumps(namespace)).replace("$REVISION", json.dumps(revision))
    result = source.query(expression, at=at)
    if (
        not isinstance(result, dict) or result.get("status") != "success"
        or result.get("warnings") or result.get("infos")
        or not isinstance(result.get("data"), dict)
        or result["data"].get("resultType") != "vector"
        or not isinstance(result["data"].get("result"), list)
        or len(result["data"]["result"]) != 1
    ):
        raise CanaryEvidenceError("Prometheus returned missing or ambiguous canary evidence")
    sample = result["data"]["result"][0]
    if (
        not isinstance(sample, dict) or not isinstance(sample.get("metric"), dict)
        or sample["metric"].get("namespace") != namespace
        or sample["metric"].get("revision") != revision
        or not isinstance(sample.get("value"), list) or len(sample["value"]) != 2
        or type(sample["value"][0]) not in (int, float)
    ):
        raise CanaryEvidenceError("Prometheus evidence is not scoped to the canary revision")
    timestamp = Decimal(str(sample["value"][0]))
    if not timestamp.is_finite() or abs(timestamp - Decimal(str(at.timestamp()))) > 1:
        raise CanaryEvidenceError("Prometheus evidence has an invalid evaluation time")
    return _decimal(sample["value"][1])


def evaluate_canary(
    source: PrometheusQuery,
    *,
    policy: CanaryPolicy,
    tenant_id: str,
    model_name: str,
    revision: str,
    started_at: datetime,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Produce a review snapshot; caller must independently verify rollout state and query provenance."""
    if not isinstance(policy, CanaryPolicy) or tenant_id != policy.tenant_id or model_name != policy.model_name:
        raise CanaryEvidenceError("canary does not match trusted policy")
    if not isinstance(revision, str) or len(revision) > 63 or not _LABEL.fullmatch(revision):
        raise CanaryEvidenceError("invalid canary revision")
    if now is None:
        now = datetime.now(timezone.utc)
    if (
        not isinstance(started_at, datetime) or started_at.tzinfo is None or started_at.utcoffset() is None
        or not isinstance(now, datetime) or now.tzinfo is None or now.utcoffset() is None
        or now - started_at < timedelta(seconds=policy.minimum_duration_seconds)
    ):
        raise CanaryEvidenceError("canary observation window is incomplete")
    now = now.astimezone(timezone.utc)
    started_at = started_at.astimezone(timezone.utc)
    requests = _query_value(
        source, policy.requests_query, namespace=policy.namespace, revision=revision, at=now,
    )
    if requests < policy.minimum_requests:
        raise CanaryEvidenceError("canary request count is below policy")
    values = {}
    for metric in policy.metrics:
        value = _query_value(source, metric.query, namespace=policy.namespace, revision=revision, at=now)
        threshold = _decimal(metric.threshold)
        if (metric.direction == "minimum" and value < threshold) or (
            metric.direction == "maximum" and value > threshold
        ):
            raise CanaryEvidenceError(f"canary metric failed policy: {metric.name}")
        values[metric.name] = str(value)
    snapshot = {
        "tenant_id": tenant_id, "model_name": model_name, "namespace": policy.namespace,
        "revision": revision, "started_at": started_at.isoformat(), "observed_at": now.isoformat(),
        "minimum_duration_seconds": policy.minimum_duration_seconds,
        "minimum_requests": policy.minimum_requests, "requests_query": policy.requests_query,
        "requests": str(requests),
        "metrics": [
            {"name": metric.name, "query": metric.query, "direction": metric.direction,
             "threshold": metric.threshold, "value": values[metric.name]}
            for metric in policy.metrics
        ],
    }
    snapshot["review_sha256"] = hashlib.sha256(
        json.dumps(snapshot, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    return snapshot
