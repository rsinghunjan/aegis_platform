from types import SimpleNamespace
from urllib.parse import parse_qs, urlparse
import ssl

from botocore.credentials import Credentials
from celery import Celery
from kombu.transport.redis import Channel
import pytest
from redis import SSLConnection

import agentic.elasticache_iam as iam


@pytest.fixture
def iam_environment(monkeypatch):
    monkeypatch.setenv("AEGIS_ELASTICACHE_USER", "aegis-broker")
    monkeypatch.setenv("AEGIS_ELASTICACHE_REPLICATION_GROUP", "aegis-cache")
    monkeypatch.setenv("AWS_REGION", "us-east-1")


def test_iam_provider_signs_each_connection_with_current_credentials(
    monkeypatch, iam_environment
):
    credentials = iter([
        Credentials("first-test-key", "first-test-secret", "first-test-session"),
        Credentials("second-test-key", "second-test-secret", "second-test-session"),
    ])
    monkeypatch.setattr(
        iam, "get_session", lambda: SimpleNamespace(get_credentials=lambda: next(credentials))
    )
    provider = iam.ElastiCacheCredentialProvider()
    user, first = provider.get_credentials()
    _, second = provider.get_credentials()

    parsed = urlparse(f"https://{first}")
    query = parse_qs(parsed.query)
    assert user == "aegis-broker"
    assert parsed.netloc == "aegis-cache"
    assert query["Action"] == ["connect"]
    assert query["User"] == [user]
    assert query["X-Amz-Expires"] == ["900"]
    assert query["X-Amz-Credential"][0].startswith("first-test-key/")
    assert parse_qs(urlparse(f"https://{second}").query)["X-Amz-Credential"][0].startswith(
        "second-test-key/"
    )


def test_celery_broker_and_backend_use_iam_provider_with_tls(iam_environment):
    url = (
        "rediss://cache.example:6379/0?ssl_cert_reqs=required"
        "&credential_provider=agentic.elasticache_iam.ElastiCacheCredentialProvider"
    )
    app = Celery("iam-test", broker=url, backend=url)
    connection = app.connection_for_write()
    broker_params = {"username": "ignored", "password": "ignored"}
    Channel._process_credential_provider(None, connection.credential_provider, broker_params)
    assert isinstance(broker_params["credential_provider"], iam.ElastiCacheCredentialProvider)
    assert "username" not in broker_params and "password" not in broker_params
    assert connection.ssl["ssl_cert_reqs"] == ssl.CERT_REQUIRED
    assert isinstance(app.backend.connparams["credential_provider"], iam.ElastiCacheCredentialProvider)
    assert app.backend.connparams["connection_class"] is SSLConnection
    assert app.backend.connparams["ssl_cert_reqs"] == ssl.CERT_REQUIRED


def test_iam_provider_rejects_missing_config_and_credentials(monkeypatch, iam_environment):
    monkeypatch.delenv("AEGIS_ELASTICACHE_USER")
    with pytest.raises(RuntimeError, match="ElastiCache IAM requires"):
        iam.ElastiCacheCredentialProvider()
    monkeypatch.setenv("AEGIS_ELASTICACHE_USER", "aegis-broker")
    monkeypatch.setenv("AEGIS_ELASTICACHE_REPLICATION_GROUP", "not/a-cache")
    with pytest.raises(RuntimeError, match="ElastiCache IAM requires"):
        iam.ElastiCacheCredentialProvider()
    monkeypatch.setenv("AEGIS_ELASTICACHE_REPLICATION_GROUP", "aegis-cache")
    monkeypatch.setattr(
        iam, "get_session", lambda: SimpleNamespace(get_credentials=lambda: None)
    )
    with pytest.raises(RuntimeError, match="AWS credentials are unavailable"):
        iam.ElastiCacheCredentialProvider().get_credentials()
