import asyncio

import pytest
from starlette.requests import Request

from agentic.identity import OIDCTenantIdentity


def request_with_claims(claims):
    request = Request({"type": "http", "headers": []})
    request.state.oidc_claims = claims
    return request


@pytest.mark.parametrize(
    ("tenant", "action", "scopes", "allowed"),
    [
        ("a", "read", "aegis:read", True),
        ("a", "approve", "aegis:read", False),
        ("b", "read", "aegis:read", False),
        ("a", "read", ["aegis:read"], True),
        ("a", "read", ["aegis:read", 1], False),
        ("a", "read", "", False),
    ],
)
def test_production_authorization_requires_tenant_and_exact_action_scope(
    tenant, action, scopes, allowed
):
    identity = OIDCTenantIdentity(
        "https://id.example/jwks", "https://id.example", "aegis",
    )
    request = request_with_claims({"sub": "operator", "tenant_id": "a", "scope": scopes})
    assert asyncio.run(identity.authorize_tenant(request, tenant, action)) is allowed


def test_development_authorization_also_requires_action_scope():
    identity = OIDCTenantIdentity("https://id.example/jwks", "https://id.example", "aegis")
    request = request_with_claims({"sub": "operator", "tenant_id": ["a"]})
    assert not asyncio.run(identity.authorize_tenant(request, "a", "read"))


def test_production_environment_enables_action_scope_enforcement(monkeypatch):
    monkeypatch.setenv("OIDC_JWKS_URI", "https://id.example/jwks")
    monkeypatch.setenv("OIDC_ISSUER", "https://id.example")
    monkeypatch.setenv("OIDC_AUDIENCE", "aegis")
    monkeypatch.setenv("AEGIS_ENV", "production")
    identity = OIDCTenantIdentity.from_environment()
    request = request_with_claims({"sub": "operator", "tenant_id": "a"})
    assert not asyncio.run(identity.authorize_tenant(request, "a", "read"))


def test_production_rejects_insecure_oidc_endpoints(monkeypatch):
    monkeypatch.setenv("OIDC_JWKS_URI", "http://id.example/jwks")
    monkeypatch.setenv("OIDC_ISSUER", "https://id.example")
    monkeypatch.setenv("OIDC_AUDIENCE", "aegis")
    monkeypatch.setenv("AEGIS_ENV", "production")
    with pytest.raises(RuntimeError, match="OIDC_JWKS_URI"):
        OIDCTenantIdentity.from_environment()
