"""Export and independently recheck externally anchored agent evidence snapshots."""
from __future__ import annotations

import json
from typing import Any

from agentic.evidence_anchor import EvidenceAnchorBackend
from agentic.runtime import AgentRuntime, _hash


class ActionReceiptError(RuntimeError):
    pass


def _ordered_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not events or len(events) > 1000:
        raise ActionReceiptError("receipt evidence count is invalid")
    by_previous: dict[str | None, dict[str, Any]] = {}
    seen_hashes: set[str] = set()
    for event in events:
        if (
            not isinstance(event, dict)
            or set(event) != {"kind", "metadata", "previous_sha256", "sha256"}
            or not isinstance(event["kind"], str)
            or not isinstance(event["metadata"], dict)
            or not isinstance(event["sha256"], str)
            or (
                event["previous_sha256"] is not None
                and not isinstance(event["previous_sha256"], str)
            )
        ):
            raise ActionReceiptError("receipt contains malformed evidence")
        previous = event["previous_sha256"]
        digest = event["sha256"]
        if (
            previous in by_previous
            or digest in seen_hashes
            or digest != _hash({
                "previous_sha256": previous,
                "kind": event["kind"],
                "metadata": event["metadata"],
            })
        ):
            raise ActionReceiptError("receipt evidence chain is invalid")
        by_previous[previous] = event
        seen_hashes.add(digest)
    ordered = []
    current: str | None = None
    while current in by_previous:
        event = by_previous[current]
        ordered.append(event)
        current = event["sha256"]
        if len(ordered) > len(events):
            raise ActionReceiptError("receipt evidence chain is invalid")
    if len(ordered) != len(events):
        raise ActionReceiptError("receipt evidence chain is incomplete")
    return ordered


def verify_action_receipt(
    receipt: dict[str, Any], backend: EvidenceAnchorBackend
) -> None:
    """Verify the exact chain head against a separately configured external backend."""
    if (
        not isinstance(receipt, dict)
        or set(receipt) != {
            "schema", "tenant_id", "run_id", "head_sha256",
            "events", "anchor_backend", "anchor_proof",
        }
        or receipt.get("schema") != "aegis.action-receipt/v1"
        or not isinstance(receipt.get("tenant_id"), str)
        or not receipt["tenant_id"]
        or not isinstance(receipt.get("run_id"), str)
        or not receipt["run_id"]
        or not isinstance(receipt.get("events"), list)
        or receipt.get("anchor_backend") != backend.name
    ):
        raise ActionReceiptError("receipt is malformed or has an untrusted backend")
    ordered = _ordered_events(receipt["events"])
    if not any(item["kind"] in {"tool_result", "tool_failure", "interrupted_execution"} for item in ordered):
        raise ActionReceiptError("run has no recorded action execution")
    head = ordered[-1]["sha256"]
    proof = receipt.get("anchor_proof")
    if (
        receipt.get("head_sha256") != head
        or not isinstance(proof, dict)
        or proof.get("tenant_id") != receipt["tenant_id"]
        or proof.get("run_id") != receipt["run_id"]
        or proof.get("head_sha256") != head
        or not isinstance(proof.get("anchor_id"), str)
        or not proof["anchor_id"]
    ):
        raise ActionReceiptError("receipt does not match the external anchor")
    try:
        verified = backend.verify(proof)
    except Exception as exc:
        raise ActionReceiptError("external receipt verification failed") from exc
    if verified is not True:
        raise ActionReceiptError("external receipt verification failed")


def build_action_receipt(
    runtime: AgentRuntime, tenant_id: str, run_id: str
) -> dict[str, Any]:
    backend = runtime.evidence_anchor_backend
    if backend is None:
        raise ActionReceiptError("external evidence anchoring is not configured")
    evidence = runtime.list_evidence(run_id, tenant_id)
    ordered = _ordered_events([
        {
            "kind": item.kind,
            "metadata": item.metadata,
            "previous_sha256": item.previous_sha256,
            "sha256": item.sha256,
        }
        for item in evidence
    ])
    if not any(item["kind"] in {"tool_result", "tool_failure", "interrupted_execution"} for item in ordered):
        raise ActionReceiptError("run has no recorded action execution")
    head = ordered[-1]["sha256"]
    try:
        proofs = backend.list_anchors(run_id, tenant_id)
    except Exception as exc:
        raise ActionReceiptError("external evidence anchors are unavailable") from exc
    if not isinstance(proofs, list):
        raise ActionReceiptError("external evidence anchors are invalid")
    matching = [
        proof for proof in proofs
        if isinstance(proof, dict)
        and proof.get("tenant_id") == tenant_id
        and proof.get("run_id") == run_id
        and proof.get("head_sha256") == head
    ]
    if not matching:
        raise ActionReceiptError("current evidence snapshot has not been externally anchored")
    receipt = {
        "schema": "aegis.action-receipt/v1",
        "tenant_id": tenant_id,
        "run_id": run_id,
        "head_sha256": head,
        "events": ordered,
        "anchor_backend": backend.name,
        "anchor_proof": matching[-1],
    }
    try:
        if len(json.dumps(receipt, allow_nan=False).encode()) > 1_000_000:
            raise ActionReceiptError("receipt is too large")
    except (TypeError, ValueError) as exc:
        raise ActionReceiptError("receipt is not valid JSON") from exc
    verify_action_receipt(receipt, backend)
    return receipt
