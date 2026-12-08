import json
import hashlib

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from api.model_signing import SigningError, sign_model_artifact, verify_model_artifact
from services.feedback_loop import export_retraining_manifest, verify_retraining_manifest


@pytest.fixture
def keys(monkeypatch):
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    monkeypatch.setenv(
        "AEGIS_MODEL_SIGN_PRIVATE_KEY",
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        ).decode(),
    )
    monkeypatch.setenv(
        "AEGIS_MODEL_SIGN_PUBLIC_KEY",
        key.public_key()
        .public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)
        .decode(),
    )


def manifest():
    signals = [{"run_id_sha256": "a" * 64, "run_sha256": "b" * 64, "ratings": [5, 3], "verification_failures": 0}]
    return export_retraining_manifest(signals)


def test_sign_and_verify_roundtrip_detects_tampering(tmp_path, keys):
    artifact = tmp_path / "model.bin"
    artifact.write_bytes(b"weights")
    sig = sign_model_artifact(str(artifact), "k")
    assert verify_model_artifact(str(artifact), sig)
    artifact.write_bytes(b"tampered")
    assert not verify_model_artifact(str(artifact), sig)


def test_signing_fails_closed_without_key(tmp_path, monkeypatch):
    monkeypatch.delenv("AEGIS_MODEL_SIGN_PRIVATE_KEY", raising=False)
    monkeypatch.delenv("AEGIS_MODEL_SIGN_PUBLIC_KEY", raising=False)
    artifact = tmp_path / "m.bin"
    artifact.write_bytes(b"x")
    with pytest.raises(SigningError):
        sign_model_artifact(str(artifact))
    assert not verify_model_artifact(str(artifact))


def test_manifest_requires_matching_approved_hash():
    m = manifest()
    assert verify_retraining_manifest(m, m["manifest_sha256"].upper()) == m["manifest_sha256"]
    with pytest.raises(ValueError):
        verify_retraining_manifest(m, "0" * 64)
    forged = json.loads(json.dumps(m))
    forged["rows"][0]["mean_rating"] = 5.0
    with pytest.raises(ValueError):
        verify_retraining_manifest(forged, m["manifest_sha256"])
    with pytest.raises(ValueError):
        verify_retraining_manifest({**m, "schema": "other"}, m["manifest_sha256"])


def test_registry_refuses_unsigned_registration(tmp_path, monkeypatch):
    from unittest import mock

    from api import mlflow_registry

    monkeypatch.delenv("AEGIS_MODEL_SIGN_PRIVATE_KEY", raising=False)
    monkeypatch.setenv("AEGIS_MODEL_REGISTRY_DIR", str(tmp_path / "reg"))
    art = tmp_path / "model.bin"
    art.write_bytes(b"x")
    with mock.patch.object(mlflow_registry, "_download_mlflow_artifact", return_value=str(art)):
        with pytest.raises(SigningError):
            mlflow_registry.promote_run_to_registry("r", "model.bin", "m", "1", sign_key="k")
    assert not (tmp_path / "reg").exists()


@pytest.mark.parametrize(("name", "value"), [
    ("AEGIS_ENV", "production"), ("ENVIRONMENT", "prod"),
    ("ENV", "production"), ("AEGIS_PRODUCTION", "true"),
])
def test_legacy_mlflow_registration_is_blocked_in_production(tmp_path, monkeypatch, name, value):
    from api import mlflow_registry

    monkeypatch.setenv(name, value)
    monkeypatch.setenv("AEGIS_MODEL_REGISTRY_DIR", str(tmp_path / "registry"))
    monkeypatch.setattr(
        mlflow_registry, "_download_mlflow_artifact",
        lambda *_args: pytest.fail("production must not download the model"),
    )
    with pytest.raises(RuntimeError, match="disabled in production"):
        mlflow_registry.promote_run_to_registry("r", "model.bin", "m")
    with pytest.raises(RuntimeError, match="disabled in production"):
        mlflow_registry._register("m", "1", "model.bin", [], {})
    assert not (tmp_path / "registry").exists()


def test_registry_requires_evaluated_artifact_when_digest_is_supplied(tmp_path, monkeypatch, keys):
    from unittest import mock
    from api import mlflow_registry

    monkeypatch.setenv("AEGIS_MODEL_REGISTRY_DIR", str(tmp_path / "reg"))
    artifact = tmp_path / "model.bin"
    artifact.write_bytes(b"different model")
    expected = hashlib.sha256(b"evaluated model").hexdigest()
    with mock.patch.object(mlflow_registry, "_download_mlflow_artifact", return_value=str(artifact)):
        with pytest.raises(ValueError, match="does not match"):
            mlflow_registry.promote_run_to_registry(
                "r", "model.bin", "m", "1", sign_key="k",
                expected_artifact_sha256=expected,
            )
    assert not (tmp_path / "reg").exists()
    assert not artifact.with_suffix(".bin.sig").exists()
    with mock.patch.object(mlflow_registry, "_download_mlflow_artifact", return_value=str(artifact)):
        result = mlflow_registry.promote_run_to_registry(
            "r", "model.bin", "m", "1", sign_key="k",
            expected_artifact_sha256=hashlib.sha256(b"different model").hexdigest(),
        )
    assert result["registered"]


def test_promotion_cli_requires_passing_digest_and_passes_it_to_registry(tmp_path, monkeypatch, capsys):
    import sys
    from api import mlflow_registry
    from scripts import promote_mlflow_run

    validation_file = tmp_path / "evaluation.json"
    captured = []
    monkeypatch.setattr(mlflow_registry, "promote_run_to_registry", lambda **kwargs: captured.append(kwargs) or {})
    monkeypatch.setattr(
        sys, "argv",
        ["promote_mlflow_run.py", "--run-id", "r", "--artifact-path", "model.bin",
         "--model-name", "m", "--validation-result", str(validation_file)],
    )
    validation_file.write_text(json.dumps({"status": "passed", "artifact_sha256": "a" * 64}))
    promote_mlflow_run.main()
    assert captured[0]["expected_artifact_sha256"] == "a" * 64
    capsys.readouterr()

    for validation in (
        {"status": "failed", "artifact_sha256": "a" * 64},
        {"status": "passed", "artifact_sha256": "invalid"},
    ):
        validation_file.write_text(json.dumps(validation))
        with pytest.raises(ValueError, match="validation result"):
            promote_mlflow_run.main()
    assert len(captured) == 1


def test_signed_registration_and_cli_manifest_gate(tmp_path, monkeypatch, keys):
    import subprocess
    import sys
    from unittest import mock

    from api import mlflow_registry

    monkeypatch.setenv("AEGIS_MODEL_REGISTRY_DIR", str(tmp_path / "reg"))
    art = tmp_path / "model.bin"
    art.write_bytes(b"weights")
    with mock.patch.object(mlflow_registry, "_download_mlflow_artifact", return_value=str(art)):
        res = mlflow_registry.promote_run_to_registry("r", "model.bin", "m", "1", sign_key="k")
    meta = json.loads((tmp_path / "reg" / "m" / "1" / "model_signature.json").read_text())
    assert res["registered"] and meta["sha256"] and meta["signatures"] == ["model.bin.sig"]
    assert verify_model_artifact(res["artifact_local_path"], res["signed_paths"][0])
    with mock.patch.object(mlflow_registry, "_download_mlflow_artifact", return_value=str(art)):
        with pytest.raises(FileExistsError):
            mlflow_registry.promote_run_to_registry("r", "model.bin", "m", "1", sign_key="k")
    with pytest.raises(ValueError):
        mlflow_registry._register("../x", "1", str(art), [], {})

    bad = tmp_path / "manifest.json"
    bad.write_text(json.dumps(manifest()))
    proc = subprocess.run(
        [sys.executable, "scripts/promote_mlflow_run.py", "--run-id", "r", "--artifact-path", "model.bin",
         "--model-name", "m2", "--manifest", str(bad), "--approved-manifest-sha256", "0" * 64],
        capture_output=True, text=True,
    )
    assert proc.returncode != 0 and "approved value" in proc.stderr
    assert not (tmp_path / "reg" / "m2").exists()
