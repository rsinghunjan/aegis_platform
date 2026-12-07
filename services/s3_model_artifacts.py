"""Read a specific S3 object version and verify its model-artifact digest."""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any


class S3ArtifactError(ValueError):
    pass


@dataclass(frozen=True)
class VerifiedS3Artifact:
    bucket: str
    key: str
    version_id: str
    bucket_owner: str
    sha256: str
    content: bytes = field(repr=False)


def read_verified_model_version(
    client: Any,
    *,
    bucket: str,
    key: str,
    version_id: str,
    expected_bucket_owner: str,
    expected_sha256: str,
    max_bytes: int,
) -> VerifiedS3Artifact:
    """Fetch one immutable S3 version; identity and limits come from trusted policy."""
    if (
        not isinstance(bucket, str) or not bucket or bucket != bucket.strip()
        or not isinstance(key, str) or not key or len(key.encode("utf-8")) > 1024
        or not isinstance(version_id, str) or not version_id
        or version_id != version_id.strip() or version_id == "null"
        or len(version_id.encode("utf-8")) > 1024
        or not isinstance(expected_bucket_owner, str)
        or not re.fullmatch(r"[0-9]{12}", expected_bucket_owner)
        or not isinstance(expected_sha256, str)
        or not re.fullmatch(r"[0-9a-f]{64}", expected_sha256)
        or type(max_bytes) is not int or max_bytes < 1
    ):
        raise S3ArtifactError("invalid versioned artifact request")
    response = client.get_object(
        Bucket=bucket,
        Key=key,
        VersionId=version_id,
        ExpectedBucketOwner=expected_bucket_owner,
    )
    body = response.get("Body")
    if body is None or not callable(getattr(body, "read", None)) or not callable(getattr(body, "close", None)):
        raise S3ArtifactError("S3 did not return a readable object")
    try:
        length = response.get("ContentLength")
        if response.get("VersionId") != version_id:
            raise S3ArtifactError("S3 returned a different object version")
        if type(length) is not int or not 0 < length <= max_bytes:
            raise S3ArtifactError("S3 object size is invalid or exceeds the limit")
        content = bytearray()
        digest = hashlib.sha256()
        while True:
            chunk = body.read(min(65536, max_bytes + 1 - len(content)))
            if not isinstance(chunk, bytes):
                raise S3ArtifactError("S3 returned invalid object data")
            if not chunk:
                break
            content.extend(chunk)
            if len(content) > max_bytes:
                raise S3ArtifactError("S3 object exceeds the size limit")
            digest.update(chunk)
        if len(content) != length:
            raise S3ArtifactError("S3 object length did not match its response")
        sha256 = digest.hexdigest()
        if sha256 != expected_sha256:
            raise S3ArtifactError("S3 object digest does not match the approved artifact")
        return VerifiedS3Artifact(
            bucket=bucket, key=key, version_id=version_id,
            bucket_owner=expected_bucket_owner, sha256=sha256, content=bytes(content),
        )
    finally:
        body.close()
