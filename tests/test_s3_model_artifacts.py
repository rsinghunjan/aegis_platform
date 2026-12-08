import hashlib
import io

import pytest
from botocore.exceptions import ClientError
from botocore.response import StreamingBody
from botocore.session import get_session
from botocore.stub import Stubber

from services.s3_model_artifacts import S3ArtifactError, read_verified_model_version


CONTENT = b"private model artifact"
OWNER = "123456789012"
DIGEST = hashlib.sha256(CONTENT).hexdigest()


def request(**changes):
    return {
        "bucket": "model-bucket", "key": "tenant/model.bin", "version_id": "version-1",
        "expected_bucket_owner": OWNER, "expected_sha256": DIGEST, "max_bytes": 100,
        **changes,
    }


class Body:
    def __init__(self, content=CONTENT, error=None):
        self.content = io.BytesIO(content)
        self.closed = False
        self.error = error

    def read(self, size):
        if self.error:
            raise self.error
        return self.content.read(size)

    def close(self):
        self.closed = True
        self.content.close()


class FakeS3:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def get_object(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


def test_botocore_fetches_exact_version_and_expected_owner():
    client = get_session().create_client(
        "s3", region_name="us-east-1", aws_access_key_id="test", aws_secret_access_key="test",
    )
    expected = {
        "Bucket": "model-bucket", "Key": "tenant/model.bin",
        "VersionId": "version-1", "ExpectedBucketOwner": OWNER,
    }
    response = {
        "Body": StreamingBody(io.BytesIO(CONTENT), len(CONTENT)),
        "VersionId": "version-1", "ContentLength": len(CONTENT),
    }
    with Stubber(client) as stub:
        stub.add_response("get_object", response, expected)
        result = read_verified_model_version(client, **request())
        stub.assert_no_pending_responses()
    assert result.content == CONTENT
    assert result.sha256 == DIGEST
    assert result.version_id == "version-1"
    assert result.bucket_owner == OWNER
    assert "private model artifact" not in repr(result)


@pytest.mark.parametrize("changes", [
    {"version_id": ""}, {"version_id": "null"}, {"version_id": " version-1"},
    {"bucket": ""}, {"key": ""}, {"expected_bucket_owner": "account"},
    {"expected_sha256": "A" * 64}, {"max_bytes": 0}, {"max_bytes": True},
])
def test_invalid_requests_fail_before_s3(changes):
    client = FakeS3({})
    with pytest.raises(S3ArtifactError, match="invalid versioned artifact request"):
        read_verified_model_version(client, **request(**changes))
    assert client.calls == []


@pytest.mark.parametrize(("response_changes", "request_changes", "message"), [
    ({"VersionId": "different"}, {}, "different object version"),
    ({"ContentLength": None}, {}, "object size"),
    ({"ContentLength": 0}, {}, "object size"),
    ({"ContentLength": 101}, {}, "object size"),
    ({"ContentLength": 10}, {}, "length did not match"),
    ({}, {"expected_sha256": "a" * 64}, "digest does not match"),
])
def test_wrong_version_size_or_digest_never_returns_content(response_changes, request_changes, message):
    body = Body()
    response = {"Body": body, "VersionId": "version-1", "ContentLength": len(CONTENT)}
    response.update(response_changes)
    with pytest.raises(S3ArtifactError, match=message):
        read_verified_model_version(FakeS3(response), **request(**request_changes))
    assert body.closed


def test_excess_and_failed_stream_are_closed():
    for body, message in ((Body(CONTENT + b"x" * 100), "size limit"), (Body(error=OSError("read failed")), "read failed")):
        client = FakeS3({"Body": body, "VersionId": "version-1", "ContentLength": len(CONTENT)})
        with pytest.raises((S3ArtifactError, OSError), match=message):
            read_verified_model_version(client, **request())
        assert body.closed


def test_access_denial_is_not_treated_as_missing_or_success():
    client = get_session().create_client(
        "s3", region_name="us-east-1", aws_access_key_id="test", aws_secret_access_key="test",
    )
    expected = {
        "Bucket": "model-bucket", "Key": "tenant/model.bin",
        "VersionId": "version-1", "ExpectedBucketOwner": OWNER,
    }
    with Stubber(client) as stub:
        stub.add_client_error("get_object", service_error_code="AccessDenied", expected_params=expected)
        with pytest.raises(ClientError, match="AccessDenied"):
            read_verified_model_version(client, **request())
