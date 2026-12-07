import io
import json
import time
from types import SimpleNamespace
from urllib.error import URLError

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient

import agentic.authorization as authorization
from agentic.runtime import AgentRuntime, AgentStore
from agentic.worker import AgentPrincipal
from production import create_app


def test_oidc_requires_both_tenant_membership_and_action_scope(monkeypatch, tmp_path):
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    monkeypatch.setenv("OIDC_ISSUER", "https://issuer.example")
    monkeypatch.setenv("OIDC_AUDIENCE", "aegis")
    monkeypatch.setenv("OIDC_JWKS_URI", "https://issuer.example/jwks")
    monkeypatch.setenv("AEGIS_AUTHORIZATION_SOURCES", "oidc")
    monkeypatch.setattr(
        jwt, "PyJWKClient",
        lambda *_args, **_kwargs: SimpleNamespace(
            get_signing_key_from_jwt=lambda _token: SimpleNamespace(key=key.public_key())
        ),
    )
    runtime = AgentRuntime(store=AgentStore(f"sqlite:///{tmp_path / 'agent.db'}"))
    app = create_app(runtime)

    def token(tenant, scopes, subject="operator"):
        return jwt.encode({
            "iss": "https://issuer.example",
            "aud": "aegis",
            "sub": subject,
            "exp": int(time.time()) + 60,
            "tenant_id": tenant,
            "scope": scopes,
        }, key, algorithm="RS256")

    with TestClient(app) as client:
        def status(tenant, scopes, requested="tenant-a"):
            return client.get(
                "/operator/governance/status",
                params={"tenant_id": requested},
                headers={"Authorization": f"Bearer {token(tenant, scopes)}"},
            ).status_code

        assert status("tenant-a", "aegis:operator_read") == 200
        assert status("tenant-a", "aegis:read") == 403
        assert status("tenant-b", "aegis:operator_read") == 403
        denied_approval = client.post(
            "/operator/ai/policy/proposals/not-found/approve",
            headers={"Authorization": f"Bearer {token('tenant-a', 'aegis:operator_read')}"},
            json={"tenant_id": "tenant-a"},
        )
        assert denied_approval.status_code == 403
        permitted_approval = client.post(
            "/operator/ai/policy/proposals/not-found/approve",
            headers={"Authorization": f"Bearer {token('tenant-a', 'aegis:approve')}"},
            json={"tenant_id": "tenant-a"},
        )
        assert permitted_approval.status_code == 404
        assert client.get(
            "/operator/governance/status", params={"tenant_id": "tenant-a"}
        ).status_code == 401

    monkeypatch.setenv("AEGIS_AUTHORIZATION_SOURCES", "oidc,opa")
    monkeypatch.setenv("AEGIS_AUTHORIZATION_OPA_URL", "https://opa.example/v1/data/allow")
    sent = []

    def deny_opa(request, timeout):
        sent.append(json.loads(request.data))
        return io.BytesIO(b'{"result": false}')

    monkeypatch.setattr(authorization, "_open_without_redirects", deny_opa)
    with TestClient(create_app(runtime)) as client:
        response = client.get(
            "/operator/governance/status",
            params={"tenant_id": "tenant-a"},
            headers={"Authorization": f"Bearer {token('tenant-a', 'aegis:operator_read')}"},
        )
        assert response.status_code == 403
        assert sent[0]["input"]["principal"]["principal_id"] == "operator"


def test_opa_and_custom_require_all_to_allow(monkeypatch, tmp_path):
    monkeypatch.setenv("AEGIS_AUTHORIZATION_SOURCES", "opa,custom")
    monkeypatch.setenv("AEGIS_AUTHORIZATION_OPA_URL", "https://opa.example/v1/data/aegis/allow")
    monkeypatch.setenv("AEGIS_AUTHORIZATION_OPA_TOKEN", "test-token")
    calls = []
    result = {"result": True}

    def opa(request, timeout):
        calls.append((json.loads(request.data), dict(request.header_items()), timeout))
        return io.BytesIO(json.dumps(result).encode())

    monkeypatch.setattr(authorization, "_open_without_redirects", opa)
    runtime = AgentRuntime(store=AgentStore(f"sqlite:///{tmp_path / 'agent.db'}"))
    custom_allowed = [True]
    app = create_app(
        runtime,
        principal_resolver=lambda _request: AgentPrincipal(principal_id="trusted"),
        tenant_authorizer=lambda *_args: custom_allowed[0],
    )
    with TestClient(app) as client:
        def check():
            return client.get(
                "/operator/governance/status", params={"tenant_id": "tenant-a"}
            ).status_code

        assert check() == 200
        assert calls[0][0]["input"]["principal"]["principal_id"] == "trusted"
        assert calls[0][0]["input"]["tenant_id"] == "tenant-a"
        assert calls[0][0]["input"]["action"] == "operator_read"
        assert calls[0][1]["Authorization"] == "Bearer test-token"
        result["result"] = False
        assert check() == 403
        result["result"] = True
        custom_allowed[0] = False
        assert check() == 403
        custom_allowed[0] = True
        result["result"] = "true"
        assert check() == 503

        def unavailable(*_args, **_kwargs):
            raise URLError("unavailable")

        monkeypatch.setattr(authorization, "_open_without_redirects", unavailable)
        assert check() == 503


def test_authorization_sources_fail_closed_when_missing(monkeypatch, tmp_path):
    monkeypatch.setenv("AEGIS_AUTHORIZATION_SOURCES", "custom")
    runtime = AgentRuntime(store=AgentStore(f"sqlite:///{tmp_path / 'agent.db'}"))
    with pytest.raises(RuntimeError, match="custom authorization"):
        with TestClient(create_app(runtime)):
            pass


def test_global_prompt_and_routing_endpoints_are_blocked_in_production(
    monkeypatch, tmp_path
):
    runtime = AgentRuntime(store=AgentStore(f"sqlite:///{tmp_path / 'agent.db'}"))
    app = create_app(
        runtime,
        tenant_authorizer=lambda *_args: True,
        principal_resolver=lambda _request: AgentPrincipal(principal_id="operator"),
    )
    with TestClient(app) as client:
        monkeypatch.setenv("AEGIS_ENV", "production")
        responses = [
            client.get("/operator/ai/prompts", params={"tenant_id": "tenant-a"}),
            client.post(
                "/operator/ai/prompts",
                json={"tenant_id": "tenant-a", "template": "{context} {query}"},
            ),
            client.post(
                "/operator/ai/prompts/1/promote", json={"tenant_id": "tenant-a"}
            ),
            client.post(
                "/operator/ai/routing/apply",
                json={"tenant_id": "tenant-a", "order": ["echo"]},
            ),
        ]
        assert all(response.status_code == 503 for response in responses)


@pytest.mark.parametrize("endpoint", ["http://opa.example/allow", "https://user:pass@opa/allow"])
def test_opa_rejects_unsafe_urls(endpoint):
    with pytest.raises(ValueError):
        authorization.OpaAuthorizer(endpoint)
