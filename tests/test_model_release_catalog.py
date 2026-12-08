import base64
import json

import pytest

from services.model_approval_evidence import ModelApprovalEvidenceError
from services.model_release_catalog import (
    ModelReleaseCatalog,
    ModelReleaseCatalogError,
    model_release_catalog_from_environment,
)


KEY_ARN = "arn:aws:kms:us-east-1:123456789012:key/12345678-1234-1234-1234-123456789abc"
ARTIFACT = "a" * 64
EVALUATION = "b" * 64
REPORT = b'{"metrics":[{"name":"accuracy","slice":"overall","value":0.95,"samples":100}]}'


def release():
    return {
        "tenant_id": "tenant-a",
        "model_name": "incident-priority",
        "artifact_sha256": ARTIFACT,
        "evaluation_sha256": EVALUATION,
        "artifact": {
            "bucket": "tenant-models",
            "key": "models/incident-priority/model.bin",
            "version_id": "version-1",
            "expected_bucket_owner": "123456789012",
            "max_bytes": 1024,
        },
        "evaluation_envelope": {
            "payloadType": "application/vnd.in-toto+json",
            "payload": "cGF5bG9hZA==",
            "signatures": [],
        },
        "evaluation_report_base64": base64.b64encode(REPORT).decode("ascii"),
        "policy": {
            "tenant_id": "tenant-a",
            "model_name": "incident-priority",
            "dataset_sha256": "c" * 64,
            "evaluator_image_sha256": "d" * 64,
            "signing_key_arn": KEY_ARN,
            "kubernetes_namespace": "tenant-a-evaluation",
            "kubernetes_runtime_class": "gvisor",
            "max_age_seconds": 3600,
            "metrics": [{
                "name": "accuracy",
                "slice": "overall",
                "direction": "minimum",
                "threshold": "0.9",
                "min_samples": 100,
            }],
        },
    }


def catalog(releases=None):
    return {
        "schema_version": 1,
        "aws_region": "us-west-2",
        "releases": [release()] if releases is None else releases,
    }


def test_catalog_resolves_only_configured_release_and_pins_kms_key():
    calls = []

    def client_factory(service, **kwargs):
        calls.append((service, kwargs))
        return object()

    resolver = ModelReleaseCatalog(catalog(), client_factory=client_factory)
    source = resolver("tenant-a", "incident-priority", ARTIFACT, EVALUATION)

    assert source.bucket == "tenant-models"
    assert source.key == "models/incident-priority/model.bin"
    assert source.version_id == "version-1"
    assert source.expected_bucket_owner == "123456789012"
    assert source.report_bytes == REPORT
    assert source.verifier.key_arn == KEY_ARN
    assert calls == [
        ("s3", {"region_name": "us-west-2"}),
        ("kms", {"region_name": "us-east-1"}),
    ]
    with pytest.raises(ModelApprovalEvidenceError, match="not registered"):
        resolver("tenant-b", "incident-priority", ARTIFACT, EVALUATION)


def test_catalog_rejects_duplicate_selectors_and_mismatched_policy():
    entry = release()
    with pytest.raises(ModelReleaseCatalogError, match="duplicate release"):
        ModelReleaseCatalog(catalog([entry, entry]), client_factory=lambda *_a, **_k: object())

    entry["policy"]["tenant_id"] = "tenant-b"
    with pytest.raises(ModelReleaseCatalogError, match="does not match"):
        ModelReleaseCatalog(catalog([entry]), client_factory=lambda *_a, **_k: object())


def test_catalog_rejects_different_current_policies_for_the_same_model():
    first, second = release(), release()
    second["evaluation_sha256"] = "e" * 64
    second["policy"]["metrics"][0]["threshold"] = "0.5"

    with pytest.raises(ModelReleaseCatalogError, match="conflicting current policies"):
        ModelReleaseCatalog(catalog([first, second]), client_factory=lambda *_a, **_k: object())


def test_environment_loader_rejects_duplicate_json_fields(tmp_path, monkeypatch):
    path = tmp_path / "catalog.json"
    path.write_text('{"schema_version":1,"schema_version":1}', encoding="utf-8")
    monkeypatch.setenv("AEGIS_MODEL_RELEASE_CATALOG", str(path))

    with pytest.raises(ModelReleaseCatalogError, match="duplicate catalog"):
        model_release_catalog_from_environment(client_factory=lambda *_a, **_k: object())


def test_environment_loader_reads_catalog_from_configured_file(tmp_path, monkeypatch):
    path = tmp_path / "catalog.json"
    path.write_text(json.dumps(catalog()), encoding="utf-8")
    monkeypatch.setenv("AEGIS_MODEL_RELEASE_CATALOG", str(path))

    resolver = model_release_catalog_from_environment(
        client_factory=lambda *_a, **_k: object(),
    )

    assert resolver is not None
    assert resolver("tenant-a", "incident-priority", ARTIFACT, EVALUATION).version_id == "version-1"


def test_app_uses_environment_catalog_when_no_resolver_is_injected(tmp_path, monkeypatch):
    from agentic.runtime import AgentRuntime, AgentStore
    from production import create_app

    path = tmp_path / "catalog.json"
    path.write_text(json.dumps(catalog()), encoding="utf-8")
    monkeypatch.setenv("AEGIS_MODEL_RELEASE_CATALOG", str(path))
    monkeypatch.setenv("AEGIS_AI_DATABASE_URL", f"sqlite:///{tmp_path / 'ai.db'}")
    monkeypatch.setenv("AEGIS_AUTHORIZATION_SOURCES", "custom")
    monkeypatch.setattr("boto3.client", lambda *_args, **_kwargs: object())

    runtime = AgentRuntime(store=AgentStore(f"sqlite:///{tmp_path / 'agent.db'}"))
    app = create_app(
        runtime,
        tenant_authorizer=lambda *_args: True,
        principal_resolver=lambda _request: object(),
    )

    assert app.state.model_approval_evidence_resolver(
        "tenant-a", "incident-priority", ARTIFACT, EVALUATION,
    ).version_id == "version-1"


def test_environment_loader_rejects_symlinked_catalog(tmp_path, monkeypatch):
    real_path = tmp_path / "real.json"
    real_path.write_text(json.dumps(catalog()), encoding="utf-8")
    link_path = tmp_path / "catalog.json"
    link_path.symlink_to(real_path)
    monkeypatch.setenv("AEGIS_MODEL_RELEASE_CATALOG", str(link_path))

    with pytest.raises(ModelReleaseCatalogError, match="regular file"):
        model_release_catalog_from_environment(client_factory=lambda *_a, **_k: object())
