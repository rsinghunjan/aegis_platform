import base64
import copy
import hashlib

import pytest
from botocore.session import get_session
from botocore.exceptions import ClientError
from botocore.stub import Stubber
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import padding, rsa, utils

from aegis_signing.kms_attestation import AttestationError, KMSAttestation, SIGNING_ALGORITHM


KEY_ARN = "arn:aws:kms:us-east-1:123456789012:key/12345678-1234-1234-1234-123456789abc"
OTHER_KEY_ARN = "arn:aws:kms:us-east-1:123456789012:key/87654321-1234-1234-1234-123456789abc"
PAYLOAD = b'{"_type":"https://in-toto.io/Statement/v1"}'


class FakeKMS:
    def __init__(self):
        self.key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        self.calls = []

    def sign(self, **kwargs):
        self.calls.append(kwargs)
        signature = self.key.sign(
            kwargs["Message"],
            padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=32),
            utils.Prehashed(hashes.SHA256()),
        )
        return {"KeyId": KEY_ARN, "SigningAlgorithm": SIGNING_ALGORITHM, "Signature": signature}

    def verify(self, **kwargs):
        self.calls.append(kwargs)
        try:
            self.key.public_key().verify(
                kwargs["Signature"],
                kwargs["Message"],
                padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=32),
                utils.Prehashed(hashes.SHA256()),
            )
        except InvalidSignature:
            raise ClientError(
                {"Error": {"Code": "KMSInvalidSignatureException", "Message": "invalid"}},
                "Verify",
            )
        return {"KeyId": KEY_ARN, "SigningAlgorithm": SIGNING_ALGORITHM, "SignatureValid": True}


@pytest.fixture
def kms():
    return FakeKMS()


def test_signs_dsse_pae_with_pinned_kms_key_and_verifies(kms):
    attestation = KMSAttestation(kms, KEY_ARN)
    envelope = attestation.sign(PAYLOAD)
    assert attestation.verify(envelope) == PAYLOAD
    expected_pae = b"DSSEv1 28 application/vnd.in-toto+json 43 " + PAYLOAD
    for call in kms.calls:
        assert call["KeyId"] == KEY_ARN
        assert call["Message"] == hashlib.sha256(expected_pae).digest()
        assert call["MessageType"] == "DIGEST"
        assert call["SigningAlgorithm"] == SIGNING_ALGORITHM


def test_modified_payload_or_signature_is_rejected(kms):
    attestation = KMSAttestation(kms, KEY_ARN)
    envelope = attestation.sign(PAYLOAD)
    altered_payload = copy.deepcopy(envelope)
    altered_payload["payload"] = base64.b64encode(b"other").decode("ascii")
    altered_signature = copy.deepcopy(envelope)
    signature = bytearray(base64.b64decode(envelope["signatures"][0]["sig"]))
    signature[0] ^= 1
    altered_signature["signatures"][0]["sig"] = base64.b64encode(signature).decode("ascii")
    for altered in (altered_payload, altered_signature):
        with pytest.raises(AttestationError, match="signature is invalid"):
            attestation.verify(altered)


@pytest.mark.parametrize("key", ["alias/model-signing", "12345678-1234", "", OTHER_KEY_ARN + "/alias"])
def test_requires_explicit_key_arn(kms, key):
    with pytest.raises(AttestationError, match="key ARN"):
        KMSAttestation(kms, key)


def test_untrusted_or_ambiguous_envelopes_are_rejected_before_kms(kms):
    attestation = KMSAttestation(kms, KEY_ARN)
    envelope = attestation.sign(PAYLOAD)
    altered = []
    wrong_type = copy.deepcopy(envelope)
    wrong_type["payloadType"] = "application/json"
    altered.append(wrong_type)
    wrong_key = copy.deepcopy(envelope)
    wrong_key["signatures"][0]["keyid"] = OTHER_KEY_ARN
    altered.append(wrong_key)
    extra_signature = copy.deepcopy(envelope)
    extra_signature["signatures"].append(extra_signature["signatures"][0])
    altered.append(extra_signature)
    invalid_encoding = copy.deepcopy(envelope)
    invalid_encoding["payload"] = "%%%="
    altered.append(invalid_encoding)
    noncanonical_encoding = copy.deepcopy(envelope)
    noncanonical_encoding["payload"] = "Zh=="
    altered.append(noncanonical_encoding)
    extra_field = copy.deepcopy(envelope)
    extra_field["unsigned"] = "claim"
    altered.append(extra_field)
    calls = len(kms.calls)
    for item in altered:
        with pytest.raises(AttestationError):
            attestation.verify(item)
    assert len(kms.calls) == calls


def test_invalid_kms_response_and_unavailable_kms_fail_closed(kms, monkeypatch):
    attestation = KMSAttestation(kms, KEY_ARN)
    envelope = attestation.sign(PAYLOAD)
    monkeypatch.setattr(kms, "verify", lambda **_: {
        "KeyId": OTHER_KEY_ARN,
        "SigningAlgorithm": SIGNING_ALGORITHM,
        "SignatureValid": True,
    })
    with pytest.raises(AttestationError):
        attestation.verify(envelope)

    def unavailable(**_):
        raise ClientError({"Error": {"Code": "AccessDeniedException", "Message": "denied"}}, "Verify")

    monkeypatch.setattr(kms, "verify", unavailable)
    with pytest.raises(ClientError, match="AccessDeniedException"):
        attestation.verify(envelope)


def test_invalid_signing_response_is_rejected(kms, monkeypatch):
    monkeypatch.setattr(kms, "sign", lambda **_: {
        "KeyId": OTHER_KEY_ARN,
        "SigningAlgorithm": SIGNING_ALGORITHM,
        "Signature": b"signature",
    })
    with pytest.raises(AttestationError, match="invalid signature response"):
        KMSAttestation(kms, KEY_ARN).sign(PAYLOAD)


def test_botocore_kms_request_contract():
    client = get_session().create_client(
        "kms", region_name="us-east-1",
        aws_access_key_id="test", aws_secret_access_key="test",
    )
    expected_digest = hashlib.sha256(
        b"DSSEv1 28 application/vnd.in-toto+json 43 " + PAYLOAD
    ).digest()
    common = {
        "KeyId": KEY_ARN, "Message": expected_digest,
        "MessageType": "DIGEST", "SigningAlgorithm": SIGNING_ALGORITHM,
    }
    with Stubber(client) as stub:
        stub.add_response(
            "sign",
            {"KeyId": KEY_ARN, "SigningAlgorithm": SIGNING_ALGORITHM, "Signature": b"signature"},
            common,
        )
        stub.add_response(
            "verify",
            {"KeyId": KEY_ARN, "SigningAlgorithm": SIGNING_ALGORITHM, "SignatureValid": True},
            {**common, "Signature": b"signature"},
        )
        attestation = KMSAttestation(client, KEY_ARN)
        assert attestation.verify(attestation.sign(PAYLOAD)) == PAYLOAD
        stub.assert_no_pending_responses()


def test_empty_and_oversized_payloads_are_rejected(kms):
    from aegis_signing.kms_attestation import MAX_PAYLOAD_BYTES

    attestation = KMSAttestation(kms, KEY_ARN)
    for payload in (b"", b"x" * (MAX_PAYLOAD_BYTES + 1)):
        with pytest.raises(AttestationError, match="payload"):
            attestation.sign(payload)
    assert not kms.calls
