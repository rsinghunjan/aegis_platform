"""Fail-closed OPA authorization for trusted API principals."""
from __future__ import annotations

import asyncio
import json
import math
import os
from urllib.error import URLError
from urllib.parse import urlparse
from urllib.request import Request

from fastapi import HTTPException

from agentic.evidence_anchor import _open_without_redirects
from agentic.worker import AgentPrincipal


class OpaAuthorizer:
    def __init__(self, endpoint: str, token: str | None = None, timeout: float = 2):
        parsed = urlparse(endpoint)
        local_http = parsed.scheme == "http" and parsed.hostname in {
            "localhost", "127.0.0.1", "::1"
        }
        if (
            (parsed.scheme != "https" and not local_http)
            or not parsed.hostname
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("OPA authorization URL must use HTTPS or loopback HTTP")
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("OPA authorization timeout must be positive")
        self.endpoint = endpoint
        self.token = token
        self.timeout = timeout

    @classmethod
    def from_environment(cls) -> OpaAuthorizer:
        endpoint = os.getenv("AEGIS_AUTHORIZATION_OPA_URL", "").strip()
        if not endpoint:
            raise RuntimeError("OPA authorization requires AEGIS_AUTHORIZATION_OPA_URL")
        return cls(
            endpoint,
            token=os.getenv("AEGIS_AUTHORIZATION_OPA_TOKEN"),
            timeout=float(os.getenv("AEGIS_AUTHORIZATION_OPA_TIMEOUT_SECONDS", "2")),
        )

    async def authorize(
        self, tenant_id: str, action: str, principal: AgentPrincipal
    ) -> bool:
        if not principal.principal_id:
            raise HTTPException(status_code=503, detail="trusted principal is unavailable")
        return await asyncio.to_thread(self._authorize, tenant_id, action, principal)

    def _authorize(self, tenant_id: str, action: str, principal: AgentPrincipal) -> bool:
        body = json.dumps({
            "input": {
                "tenant_id": tenant_id,
                "action": action,
                "principal": principal.dict(),
            }
        }).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        request = Request(self.endpoint, data=body, headers=headers, method="POST")
        try:
            with _open_without_redirects(request, timeout=self.timeout) as response:
                data = response.read(65537)
            if len(data) > 65536:
                raise ValueError("OPA response too large")
            result = json.loads(data)
            if not isinstance(result, dict) or type(result.get("result")) is not bool:
                raise ValueError("OPA response must contain a boolean result")
        except (URLError, OSError, UnicodeDecodeError, ValueError) as exc:
            raise HTTPException(
                status_code=503, detail="authorization policy service unavailable"
            ) from exc
        return result["result"]
