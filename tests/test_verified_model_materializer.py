import hashlib
import io

import pytest

from services.s3_model_artifacts import S3ArtifactError
from services.verified_model_materializer import (
    ModelMaterializationError,
    main,
    materialize_model_version,
)


CONTENT = b"approved model artifact"
DIGEST = hashlib.sha256(CONTENT).hexdigest()


class S3:
    def __init__(self, content=CONTENT, returned_version="version-1"):
        self.content = content
        self.returned_version = returned_version
        self.requests = []

    def get_object(self, **kwargs):
        self.requests.append(kwargs)
        return {
            "VersionId": self.returned_version,
            "ContentLength": len(self.content),
            "Body": io.BytesIO(self.content),
        }


def materialize(directory, client=None, **changes):
    kwargs = {
        "bucket": "tenant-models", "key": "model.bin", "version_id": "version-1",
        "expected_bucket_owner": "123456789012", "expected_sha256": DIGEST,
        "max_bytes": 1000, "output_directory": str(directory), "output_name": "model.joblib",
    }
    return materialize_model_version(client or S3(), **{**kwargs, **changes})


def test_publishes_exact_version_as_read_only_file(tmp_path):
    client = S3()
    result = materialize(tmp_path, client)
    assert result.read_bytes() == CONTENT
    assert result.stat().st_mode & 0o777 == 0o444
    assert sorted(path.name for path in tmp_path.iterdir()) == ["model.joblib"]
    assert client.requests == [{
        "Bucket": "tenant-models", "Key": "model.bin", "VersionId": "version-1",
        "ExpectedBucketOwner": "123456789012",
    }]


@pytest.mark.parametrize("client", [S3(content=b"tampered"), S3(returned_version="other")])
def test_bad_artifact_is_not_published(tmp_path, client):
    with pytest.raises(S3ArtifactError):
        materialize(tmp_path, client)
    assert list(tmp_path.iterdir()) == []


def test_existing_artifact_is_not_replaced_and_temporary_file_is_removed(tmp_path):
    existing = tmp_path / "model.joblib"
    existing.write_bytes(b"stable artifact")
    with pytest.raises(FileExistsError):
        materialize(tmp_path)
    assert existing.read_bytes() == b"stable artifact"
    assert list(tmp_path.iterdir()) == [existing]


def test_does_not_follow_output_symlink(tmp_path):
    target = tmp_path / "target"
    target.write_bytes(b"keep")
    (tmp_path / "model.joblib").symlink_to(target)
    with pytest.raises(FileExistsError):
        materialize(tmp_path)
    assert target.read_bytes() == b"keep"


@pytest.mark.parametrize("name", ["../model", "/model", ".", "", "nested/model"])
def test_rejects_unsafe_output_name(tmp_path, name):
    with pytest.raises(ModelMaterializationError):
        materialize(tmp_path, output_name=name)


def test_rejects_symlinked_output_directory(tmp_path):
    directory = tmp_path / "real"
    directory.mkdir()
    link = tmp_path / "link"
    link.symlink_to(directory, target_is_directory=True)
    with pytest.raises(OSError):
        materialize(link)
    assert list(directory.iterdir()) == []


def test_job_entrypoint_fails_on_tampered_content(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("boto3.client", lambda service, region_name: S3(content=b"tampered"))
    result = main([
        "--region", "us-east-1", "--bucket", "tenant-models", "--key", "model.bin",
        "--version-id", "version-1", "--expected-bucket-owner", "123456789012",
        "--expected-sha256", DIGEST, "--max-bytes", "1000",
        "--output-directory", str(tmp_path), "--output-name", "model.joblib",
    ])
    assert result == 1
    assert "model materialization failed" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []
