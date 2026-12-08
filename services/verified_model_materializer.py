"""Materialize one exact verified S3 model version for a separately isolated predictor.

This tool does not authorize deployment. A trusted controller must supply the
approved locator and isolate the destination volume from untrusted writers.
"""
from __future__ import annotations

import argparse
import os
import re
import secrets
import sys
from pathlib import Path
from typing import Any

from botocore.exceptions import BotoCoreError, ClientError

from services.s3_model_artifacts import S3ArtifactError, read_verified_model_version


_OUTPUT_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")


class ModelMaterializationError(ValueError):
    pass


def materialize_model_version(
    client: Any,
    *,
    bucket: str,
    key: str,
    version_id: str,
    expected_bucket_owner: str,
    expected_sha256: str,
    max_bytes: int,
    output_directory: str,
    output_name: str,
) -> Path:
    """Verify all bytes before publishing a new file, without replacing an existing artifact."""
    if not isinstance(output_name, str) or not _OUTPUT_NAME.fullmatch(output_name):
        raise ModelMaterializationError("invalid output file name")
    if not isinstance(output_directory, str) or not os.path.isabs(output_directory):
        raise ModelMaterializationError("an absolute output directory is required")
    artifact = read_verified_model_version(
        client, bucket=bucket, key=key, version_id=version_id,
        expected_bucket_owner=expected_bucket_owner, expected_sha256=expected_sha256,
        max_bytes=max_bytes,
    )
    directory_fd = os.open(output_directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    temporary_name = ".aegis-model-" + secrets.token_hex(16)
    temporary_created = False
    try:
        fd = os.open(
            temporary_name,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o600, dir_fd=directory_fd,
        )
        temporary_created = True
        with os.fdopen(fd, "wb") as target:
            target.write(artifact.content)
            target.flush()
            os.fchmod(target.fileno(), 0o444)
            os.fsync(target.fileno())
        os.link(
            temporary_name, output_name,
            src_dir_fd=directory_fd, dst_dir_fd=directory_fd, follow_symlinks=False,
        )
        os.fsync(directory_fd)
    finally:
        try:
            if temporary_created:
                os.unlink(temporary_name, dir_fd=directory_fd)
        finally:
            os.close(directory_fd)
    return Path(output_directory) / output_name


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Publish a verified exact S3 model version")
    parser.add_argument("--region", required=True)
    parser.add_argument("--bucket", required=True)
    parser.add_argument("--key", required=True)
    parser.add_argument("--version-id", required=True)
    parser.add_argument("--expected-bucket-owner", required=True)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--max-bytes", required=True, type=int)
    parser.add_argument("--output-directory", required=True)
    parser.add_argument("--output-name", required=True)
    args = parser.parse_args(argv)
    import boto3

    try:
        materialize_model_version(
            boto3.client("s3", region_name=args.region),
            bucket=args.bucket, key=args.key, version_id=args.version_id,
            expected_bucket_owner=args.expected_bucket_owner,
            expected_sha256=args.expected_sha256, max_bytes=args.max_bytes,
            output_directory=args.output_directory, output_name=args.output_name,
        )
    except (S3ArtifactError, ModelMaterializationError, BotoCoreError, ClientError, OSError) as exc:
        print(f"model materialization failed: {type(exc).__name__}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
