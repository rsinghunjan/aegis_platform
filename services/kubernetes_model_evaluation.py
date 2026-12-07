"""Prepare an experimental Kubernetes inference pod, without creating it.

The caller must supply trusted configuration. This specification does not
establish cluster isolation, authenticate execution, or authorize a release.
"""
from __future__ import annotations

import re
from typing import Any

from services.isolated_model_evaluation import (
    IsolatedEvaluationError,
    validate_evaluator_image,
)
from services.model_evaluation_evidence import EvaluationPolicy


_DNS_LABEL = re.compile(r"[a-z0-9](?:[-a-z0-9]*[a-z0-9])?")


def _label(value: Any) -> bool:
    return isinstance(value, str) and len(value) <= 63 and _DNS_LABEL.fullmatch(value) is not None


def build_inference_pod(
    *,
    name: str,
    namespace: str,
    service_account: str,
    runtime_class: str,
    evaluator_image: str,
    policy: EvaluationPolicy,
) -> dict[str, Any]:
    """Build a bounded, single-use pod for the framed inference entrypoint.

    All arguments must come from trusted configuration or a trusted supervisor.
    The namespace must already have independently verified network and identity
    isolation. Nothing in this function contacts or validates a cluster.
    """
    if not all(_label(value) for value in (name, namespace, service_account, runtime_class)):
        raise IsolatedEvaluationError("invalid Kubernetes inference configuration")
    validate_evaluator_image(evaluator_image, policy)
    return {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {"name": name, "namespace": namespace},
        "spec": {
            "serviceAccountName": service_account,
            "automountServiceAccountToken": False,
            "enableServiceLinks": False,
            "runtimeClassName": runtime_class,
            "restartPolicy": "Never",
            "activeDeadlineSeconds": 180,
            "hostNetwork": False,
            "hostPID": False,
            "hostIPC": False,
            "securityContext": {
                "runAsNonRoot": True,
                "runAsUser": 65532,
                "runAsGroup": 65532,
                "seccompProfile": {"type": "RuntimeDefault"},
            },
            "containers": [{
                "name": "inference",
                "image": evaluator_image,
                "imagePullPolicy": "IfNotPresent",
                "command": ["python", "-m", "services.kubernetes_model_sandbox_runner"],
                "stdin": True,
                "stdinOnce": True,
                "tty": False,
                "securityContext": {
                    "allowPrivilegeEscalation": False,
                    "readOnlyRootFilesystem": True,
                    "capabilities": {"drop": ["ALL"]},
                },
                "resources": {
                    "requests": {"cpu": "1", "memory": "1Gi", "ephemeral-storage": "64Mi"},
                    "limits": {"cpu": "1", "memory": "1Gi", "ephemeral-storage": "64Mi"},
                },
                "volumeMounts": [{"name": "tmp", "mountPath": "/tmp"}],
            }],
            "volumes": [{"name": "tmp", "emptyDir": {"medium": "Memory", "sizeLimit": "64Mi"}}],
        },
    }
