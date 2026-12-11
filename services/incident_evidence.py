"""Read-only incident telemetry from explicitly configured tenant scopes."""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Callable
from urllib.error import URLError
from urllib.parse import quote, urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


class IncidentEvidenceError(RuntimeError):
    pass


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _origin(value: str) -> str:
    parsed = urlsplit(value)
    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or parsed.username
        or parsed.password
        or parsed.path not in ("", "/")
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("incident evidence endpoints must be HTTPS origins")
    return value.rstrip("/")


@dataclass(frozen=True)
class IncidentEvidenceScope:
    """Trusted configuration, never supplied by an incident API caller.

    Backends must independently enforce the namespace and tenant scope.
    """

    namespace: str
    prometheus_url: str
    loki_url: str
    kubernetes_url: str
    prometheus_token: str = field(repr=False)
    loki_token: str = field(repr=False)
    kubernetes_token: str = field(repr=False)

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[a-z0-9](?:[-a-z0-9]{0,61}[a-z0-9])?", self.namespace):
            raise ValueError("invalid Kubernetes namespace")
        for value in (self.prometheus_url, self.loki_url, self.kubernetes_url):
            _origin(value)
        if any(
            not token or "\n" in token or "\r" in token
            for token in (self.prometheus_token, self.loki_token, self.kubernetes_token)
        ):
            raise ValueError("incident evidence requires backend credentials")


def _get_json(origin: str, path: str, params: dict[str, str], token: str) -> dict[str, Any]:
    url = _origin(origin) + path
    if params:
        url += "?" + urlencode(params)
    request = Request(url, headers={"Authorization": f"Bearer {token}", "Accept": "application/json"})
    try:
        with build_opener(_NoRedirect).open(request, timeout=5) as response:
            raw = response.read(2_000_001)
    except (OSError, URLError) as exc:
        raise IncidentEvidenceError("incident evidence backend unavailable") from exc
    if len(raw) > 2_000_000:
        raise IncidentEvidenceError("incident evidence backend response too large")
    try:
        result = json.loads(raw)
    except (ValueError, UnicodeDecodeError) as exc:
        raise IncidentEvidenceError("incident evidence backend returned invalid JSON") from exc
    if not isinstance(result, dict):
        raise IncidentEvidenceError("incident evidence backend returned invalid data")
    return result


def _timestamp(value: Any) -> str:
    try:
        number = float(value)
        if not math.isfinite(number):
            raise ValueError
        return datetime.fromtimestamp(number, timezone.utc).isoformat()
    except (ValueError, TypeError, OverflowError, OSError) as exc:
        raise IncidentEvidenceError("incident evidence has an invalid timestamp") from exc


def _iso_timestamp(value: Any) -> str:
    if not isinstance(value, str):
        raise IncidentEvidenceError("incident evidence has an invalid timestamp")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if parsed.utcoffset() is None:
            raise ValueError
        return parsed.astimezone(timezone.utc).isoformat()
    except ValueError as exc:
        raise IncidentEvidenceError("incident evidence has an invalid timestamp") from exc


class IncidentEvidenceCollector:
    """Collect a bounded snapshot; scope resolution is a trusted application responsibility."""

    def __init__(
        self,
        scope_for_tenant: Callable[[str], IncidentEvidenceScope],
        *,
        get_json: Callable[[str, str, dict[str, str], str], dict[str, Any]] = _get_json,
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ):
        self.scope_for_tenant = scope_for_tenant
        self.get_json = get_json
        self.clock = clock

    def collect(self, tenant_id: str) -> dict[str, Any]:
        try:
            scope = self.scope_for_tenant(tenant_id)
        except KeyError as exc:
            raise IncidentEvidenceError("incident evidence is not configured for this tenant") from exc
        if not isinstance(scope, IncidentEvidenceScope):
            raise IncidentEvidenceError("incident evidence is not configured for this tenant")
        now = self.clock()
        if now.utcoffset() is None:
            raise IncidentEvidenceError("incident evidence clock is not timezone-aware")
        namespace = scope.namespace
        events: list[dict[str, Any]] = []
        truncated = False

        for kind, metric in (("alert", "ALERTS"), ("metric", "up")):
            query = f'{metric}{{namespace="{namespace}"'
            if kind == "alert":
                query += ',alertstate="firing"'
            query += "}"
            response = self.get_json(
                scope.prometheus_url, "/api/v1/query",
                {"query": query, "time": str(now.timestamp())}, scope.prometheus_token,
            )
            try:
                data = response["data"]
                rows = data["result"]
                if response["status"] != "success" or data["resultType"] != "vector" or not isinstance(rows, list):
                    raise ValueError
                truncated |= len(rows) > 100
                for row in rows[:100]:
                    labels, sample = row["metric"], row["value"]
                    if (
                        not isinstance(labels, dict)
                        or labels.get("namespace") != namespace
                        or not isinstance(sample, list)
                        or len(sample) != 2
                    ):
                        raise ValueError
                    name = labels.get("alertname" if kind == "alert" else "job", metric)
                    if not isinstance(name, str) or not isinstance(sample[1], str):
                        raise ValueError
                    events.append({
                        "kind": kind, "observed_at": _timestamp(sample[0]),
                        "summary": f"{name[:200]}: {sample[1][:100]}",
                    })
            except (AttributeError, KeyError, TypeError, ValueError, IndexError) as exc:
                raise IncidentEvidenceError("invalid or out-of-scope Prometheus evidence") from exc

        response = self.get_json(
            scope.loki_url, "/loki/api/v1/query_range",
            {
                "query": f'{{namespace="{namespace}"}}',
                "start": str(int((now - timedelta(hours=1)).timestamp() * 1_000_000_000)),
                "end": str(int(now.timestamp() * 1_000_000_000)),
                "limit": "100", "direction": "backward",
            },
            scope.loki_token,
        )
        try:
            data = response["data"]
            rows = data["result"]
            if response["status"] != "success" or data["resultType"] != "streams" or not isinstance(rows, list):
                raise ValueError
            count = 0
            for row in rows:
                if row["stream"].get("namespace") != namespace or not isinstance(row["values"], list):
                    raise ValueError
                for timestamp, line in row["values"]:
                    if not isinstance(timestamp, str) or not timestamp.isdigit() or not isinstance(line, str):
                        raise ValueError
                    count += 1
                    if count <= 100:
                        events.append({
                            "kind": "log",
                            "observed_at": _timestamp(int(timestamp) / 1_000_000_000),
                            "summary": line[:1000],
                        })
            truncated |= count >= 100
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise IncidentEvidenceError("invalid or out-of-scope Loki evidence") from exc

        response = self.get_json(
            scope.kubernetes_url,
            f"/apis/apps/v1/namespaces/{quote(namespace, safe='')}/deployments",
            {"limit": "100"}, scope.kubernetes_token,
        )
        try:
            items = response["items"]
            if not isinstance(items, list):
                raise ValueError
            truncated |= bool(response.get("metadata", {}).get("continue")) or len(items) > 100
            for item in items[:100]:
                metadata = item["metadata"]
                if metadata["namespace"] != namespace or not isinstance(metadata["name"], str):
                    raise ValueError
                conditions = item.get("status", {}).get("conditions", [])
                times = [_iso_timestamp(c["lastUpdateTime"]) for c in conditions if c.get("lastUpdateTime")]
                observed_at = max(times) if times else _iso_timestamp(metadata["creationTimestamp"])
                events.append({
                    "kind": "deployment",
                    "observed_at": observed_at,
                    "summary": f"Deployment {metadata['name'][:200]} status observed",
                })
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise IncidentEvidenceError("invalid or out-of-scope Kubernetes evidence") from exc

        events.sort(key=lambda event: event["observed_at"])
        return {
            "collected_at": now.astimezone(timezone.utc).isoformat(),
            "namespace": namespace,
            "events": events,
            "truncated": truncated,
        }
