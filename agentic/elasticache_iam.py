"""Short-lived IAM credentials for the Redis broker and result backend."""
from __future__ import annotations

import os
import re
from urllib.parse import urlencode

from botocore.auth import SigV4QueryAuth
from botocore.awsrequest import AWSRequest
from botocore.session import get_session
from redis import CredentialProvider


class ElastiCacheCredentialProvider(CredentialProvider):
    def __init__(self) -> None:
        self.user = os.getenv("AEGIS_ELASTICACHE_USER", "").strip()
        self.replication_group = os.getenv("AEGIS_ELASTICACHE_REPLICATION_GROUP", "").strip()
        self.region = (os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION") or "").strip()
        if not all(
            re.fullmatch(r"[a-z0-9-]+", value)
            for value in (self.user, self.replication_group, self.region)
        ):
            raise RuntimeError(
                "ElastiCache IAM requires a user, replication group, and AWS region"
            )
        self.session = get_session()

    def get_credentials(self) -> tuple[str, str]:
        credentials = self.session.get_credentials()
        if credentials is None:
            raise RuntimeError("AWS credentials are unavailable for ElastiCache IAM")
        query = urlencode({"Action": "connect", "User": self.user})
        request = AWSRequest(
            method="GET", url=f"https://{self.replication_group}/?{query}"
        )
        SigV4QueryAuth(
            credentials.get_frozen_credentials(),
            "elasticache",
            self.region,
            expires=900,
        ).add_auth(request)
        return self.user, request.url.removeprefix("https://")
