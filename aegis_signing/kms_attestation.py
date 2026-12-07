"""DSSE envelopes signed by an explicitly trusted AWS KMS asymmetric key.

Signature verification authenticates bytes, not the truth or authorization of
the claims inside them. A release gate must separately validate the statement.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import re
from typing import Any

from botocore.exceptions import ClientError


PAYLOAD_TYPE = "application/vnd.in-toto+json"
SIGNING_ALGORITHM = "RSASSA_PSS_SHA_256"
MAX_PAYLOAD_BYTES = 1024 * 1024
MAX_SIGNATURE_BYTES = 1024
_KEY_ARN = re.compile(
    r"arn:aws(?:-[a-z0-9]+)*:kms:[a-z0-9-]+:\d{12}:key/[a-zA-Z0-9-]+"
)


class AttestationError(ValueError):
    pass


def _pae(payload: bytes) -> bytes:
    payload_type = PAYLOAD_TYPE.encode("ascii")
    return (
        b"DSSEv1 " + str(len(payload_type)).encode("ascii") + b" " + payload_type
        + b" " + str(len(payload)).encode("ascii") + b" " + payload
    )


def _decode(value: Any, maximum: int, field: str) -> bytes:
    if not isinstance(value, str) or len(value) > 4 * ((maximum + 2) // 3):
        raise AttestationError(f"invalid {field}")
    try:
        decoded = base64.b64decode(value, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise AttestationError(f"invalid {field}") from exc
    if (
        not decoded
        or len(decoded) > maximum
        or base64.b64encode(decoded).decode("ascii") != value
    ):
        raise AttestationError(f"invalid {field}")
    return decoded


class KMSAttestation:
    """Sign or verify DSSE with one pinned KMS key ARN and algorithm."""

    def __init__(self, client: Any, key_arn: str):
        if not isinstance(key_arn, str) or not _KEY_ARN.fullmatch(key_arn):
            raise AttestationError("an explicit KMS key ARN is required")
        self.client = client
        self.key_arn = key_arn

    def sign(self, payload: bytes) -> dict[str, Any]:
        if not isinstance(payload, bytes) or not 0 < len(payload) <= MAX_PAYLOAD_BYTES:
            raise AttestationError("invalid payload")
        response = self.client.sign(
            KeyId=self.key_arn,
            Message=hashlib.sha256(_pae(payload)).digest(),
            MessageType="DIGEST",
            SigningAlgorithm=SIGNING_ALGORITHM,
        )
        signature = response.get("Signature")
        if (
            response.get("KeyId") != self.key_arn
            or response.get("SigningAlgorithm") != SIGNING_ALGORITHM
            or not isinstance(signature, bytes)
            or not 0 < len(signature) <= MAX_SIGNATURE_BYTES
        ):
            raise AttestationError("KMS returned an invalid signature response")
        return {
            "payloadType": PAYLOAD_TYPE,
            "payload": base64.b64encode(payload).decode("ascii"),
            "signatures": [{
                "keyid": self.key_arn,
                "sig": base64.b64encode(signature).decode("ascii"),
            }],
        }

    def verify(self, envelope: Any) -> bytes:
        if (
            not isinstance(envelope, dict)
            or set(envelope) != {"payloadType", "payload", "signatures"}
            or envelope["payloadType"] != PAYLOAD_TYPE
            or not isinstance(envelope["signatures"], list)
            or len(envelope["signatures"]) != 1
        ):
            raise AttestationError("invalid attestation envelope")
        signature_entry = envelope["signatures"][0]
        if (
            not isinstance(signature_entry, dict)
            or set(signature_entry) != {"keyid", "sig"}
            or signature_entry["keyid"] != self.key_arn
        ):
            raise AttestationError("untrusted attestation key")
        payload = _decode(envelope["payload"], MAX_PAYLOAD_BYTES, "payload")
        signature = _decode(signature_entry["sig"], MAX_SIGNATURE_BYTES, "signature")
        try:
            response = self.client.verify(
                KeyId=self.key_arn,
                Message=hashlib.sha256(_pae(payload)).digest(),
                MessageType="DIGEST",
                Signature=signature,
                SigningAlgorithm=SIGNING_ALGORITHM,
            )
        except ClientError as exc:
            if exc.response.get("Error", {}).get("Code") == "KMSInvalidSignatureException":
                raise AttestationError("attestation signature is invalid") from exc
            raise
        if (
            response.get("KeyId") != self.key_arn
            or response.get("SigningAlgorithm") != SIGNING_ALGORITHM
            or response.get("SignatureValid") is not True
        ):
            raise AttestationError("attestation signature is invalid")
        return payload
