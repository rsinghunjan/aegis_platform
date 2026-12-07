"""Experimental Kubernetes inference supervisor; not a release authority.

The configured cluster, runtime, network policy, node identity restrictions and
supervisor permissions must be independently verified before running a model.
"""
from __future__ import annotations

import asyncio
import json
import logging
import sys
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from agentic.oci_sandbox import GVisorSandboxExecutor, SandboxExecutionError, parse_sandbox_response
from services.kubernetes_model_sandbox_runner import MAX_REQUEST_BYTES
from services.model_evaluation_evidence import EvaluationPolicy


logger = logging.getLogger(__name__)
_MAX_API_OUTPUT = 1024 * 1024
_MAX_RESULT = 1024 * 1024


@dataclass(frozen=True)
class KubernetesExecutionEvidence:
    namespace: str
    pod_uid: str
    runtime_class: str
    node_name: str
    image_id: str
    container_id: str
    started_at: datetime
    finished_at: datetime


@dataclass(frozen=True)
class KubernetesInferenceResult:
    predictions: list[Any]
    evidence: KubernetesExecutionEvidence


def _timestamp(value: Any) -> datetime:
    if not isinstance(value, str) or not value.endswith("Z"):
        raise SandboxExecutionError("kubernetes_pod_status_invalid")
    try:
        parsed = datetime.fromisoformat(value[:-1] + "+00:00")
    except ValueError as exc:
        raise SandboxExecutionError("kubernetes_pod_status_invalid") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise SandboxExecutionError("kubernetes_pod_status_invalid")
    return parsed.astimezone(timezone.utc)


def _contains(actual: Any, expected: Any) -> bool:
    if isinstance(expected, dict):
        return isinstance(actual, dict) and all(
            key in actual and _contains(actual[key], value) for key, value in expected.items()
        )
    if isinstance(expected, list):
        return isinstance(actual, list) and len(actual) == len(expected) and all(
            _contains(item, wanted) for item, wanted in zip(actual, expected)
        )
    return type(actual) is type(expected) and actual == expected


def _check_pod(pod: Any, expected: dict[str, Any], uid: str) -> None:
    if not isinstance(pod, dict):
        raise SandboxExecutionError("kubernetes_pod_invalid")
    metadata, spec = pod.get("metadata"), pod.get("spec")
    if (
        not isinstance(metadata, dict) or not isinstance(spec, dict)
        or metadata.get("uid") != uid
        or metadata.get("name") != expected["metadata"]["name"]
        or metadata.get("namespace") != expected["metadata"]["namespace"]
        or metadata.get("deletionTimestamp") is not None
        or metadata.get("ownerReferences") or metadata.get("finalizers")
    ):
        raise SandboxExecutionError("kubernetes_pod_identity_changed")
    wanted = expected["spec"]
    for key in ("serviceAccountName", "automountServiceAccountToken", "enableServiceLinks",
                "runtimeClassName", "restartPolicy", "activeDeadlineSeconds"):
        if not _contains(spec.get(key), wanted[key]):
            raise SandboxExecutionError("kubernetes_pod_spec_changed")
    if any(spec.get(key, False) is not False for key in (
        "hostNetwork", "hostPID", "hostIPC", "shareProcessNamespace",
    )):
        raise SandboxExecutionError("kubernetes_pod_spec_changed")
    if spec.get("initContainers") or spec.get("ephemeralContainers"):
        raise SandboxExecutionError("kubernetes_pod_spec_changed")
    if not _contains(spec.get("securityContext"), wanted["securityContext"]):
        raise SandboxExecutionError("kubernetes_pod_spec_changed")
    security = spec["securityContext"]
    if set(security) - {"runAsNonRoot", "runAsUser", "runAsGroup", "seccompProfile"}:
        raise SandboxExecutionError("kubernetes_pod_spec_changed")
    volumes = spec.get("volumes")
    if not isinstance(volumes, list) or len(volumes) != 1 or not _contains(volumes, wanted["volumes"]):
        raise SandboxExecutionError("kubernetes_pod_spec_changed")
    if set(volumes[0]) != {"name", "emptyDir"}:
        raise SandboxExecutionError("kubernetes_pod_spec_changed")
    containers = spec.get("containers")
    if not isinstance(containers, list) or len(containers) != 1 or not isinstance(containers[0], dict):
        raise SandboxExecutionError("kubernetes_pod_spec_changed")
    container, expected_container = containers[0], wanted["containers"][0]
    for key in ("name", "image", "imagePullPolicy", "command", "stdin", "stdinOnce"):
        if not _contains(container.get(key), expected_container[key]):
            raise SandboxExecutionError("kubernetes_pod_spec_changed")
    if container.get("tty", False) is not False:
        raise SandboxExecutionError("kubernetes_pod_spec_changed")
    if any(container.get(key) for key in (
        "args", "env", "envFrom", "ports", "lifecycle", "livenessProbe",
        "readinessProbe", "startupProbe", "workingDir", "volumeDevices",
    )):
        raise SandboxExecutionError("kubernetes_pod_spec_changed")
    mounts = container.get("volumeMounts")
    if not isinstance(mounts, list) or len(mounts) != 1 or not _contains(
        mounts, expected_container["volumeMounts"],
    ):
        raise SandboxExecutionError("kubernetes_pod_spec_changed")
    if set(mounts[0]) != {"name", "mountPath"}:
        raise SandboxExecutionError("kubernetes_pod_spec_changed")
    if not _contains(container.get("resources"), expected_container["resources"]):
        raise SandboxExecutionError("kubernetes_pod_spec_changed")
    resources = container["resources"]
    if (
        set(resources) - {"requests", "limits"}
        or set(resources["requests"]) != {"cpu", "memory", "ephemeral-storage"}
        or set(resources["limits"]) != {"cpu", "memory", "ephemeral-storage"}
    ):
        raise SandboxExecutionError("kubernetes_pod_spec_changed")
    container_security = container.get("securityContext")
    if not _contains(container_security, expected_container["securityContext"]):
        raise SandboxExecutionError("kubernetes_pod_spec_changed")
    if set(container_security) - {"allowPrivilegeEscalation", "readOnlyRootFilesystem", "capabilities"}:
        raise SandboxExecutionError("kubernetes_pod_spec_changed")
    if set(container_security["capabilities"]) != {"drop"}:
        raise SandboxExecutionError("kubernetes_pod_spec_changed")


def _status(pod: dict[str, Any], digest: str) -> tuple[str, dict[str, Any]]:
    status = pod.get("status")
    if not isinstance(status, dict):
        raise SandboxExecutionError("kubernetes_pod_status_invalid")
    containers = status.get("containerStatuses")
    if not isinstance(containers, list) or len(containers) != 1 or not isinstance(containers[0], dict):
        raise SandboxExecutionError("kubernetes_pod_status_invalid")
    container = containers[0]
    image_id = container.get("imageID")
    if (
        container.get("name") != "inference"
        or type(container.get("restartCount")) is not int or container["restartCount"] != 0
        or not isinstance(image_id, str)
        or not (image_id == "sha256:" + digest or image_id.endswith("@sha256:" + digest))
        or not isinstance(container.get("containerID"), str) or not container["containerID"]
    ):
        raise SandboxExecutionError("kubernetes_pod_status_invalid")
    state = container.get("state")
    phase = status.get("phase")
    if not isinstance(state, dict) or phase not in ("Running", "Succeeded", "Failed"):
        raise SandboxExecutionError("kubernetes_pod_status_invalid")
    return phase, state


class KubernetesModelSupervisor:
    """Run one inference request in a preconfigured, independently verified cluster."""

    def __init__(
        self, *, namespace: str, service_account: str, runtime_class: str,
        evaluator_image: str, policy: EvaluationPolicy, context: str,
        kubectl: str = "kubectl",
    ):
        from services.kubernetes_model_evaluation import build_inference_pod

        if (
            not isinstance(context, str) or not context or context.startswith("-")
            or not isinstance(kubectl, str) or not kubectl or kubectl.startswith("-")
        ):
            raise SandboxExecutionError("invalid_kubernetes_client_configuration")
        build_inference_pod(
            name="aegis-model-validation", namespace=namespace,
            service_account=service_account, runtime_class=runtime_class,
            evaluator_image=evaluator_image, policy=policy,
        )
        self.namespace = namespace
        self.service_account = service_account
        self.runtime_class = runtime_class
        self.evaluator_image = evaluator_image
        self.policy = policy
        self.context = context
        self.kubectl = kubectl
        if (
            namespace != policy.kubernetes_namespace
            or runtime_class != policy.kubernetes_runtime_class
        ):
            raise SandboxExecutionError("Kubernetes configuration does not match trusted policy")

    async def _command(
        self, *args: str, data: bytes | None = None,
        max_output: int = _MAX_API_OUTPUT, keep_stdin_open: bool = False,
    ) -> bytes:
        try:
            process = await asyncio.create_subprocess_exec(
                self.kubectl, "--context", self.context, "--namespace", self.namespace,
                "--request-timeout=120s", *args,
                stdin=asyncio.subprocess.PIPE if data is not None else asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
            )
        except OSError as exc:
            raise SandboxExecutionError("kubernetes_client_start_failed") from exc
        try:
            if data is not None:
                process.stdin.write(data)
                await process.stdin.drain()
                if not keep_stdin_open:
                    process.stdin.close()
            output = await GVisorSandboxExecutor._read_output(process.stdout, max_output)
            if data is not None and keep_stdin_open:
                process.stdin.close()
            code = await process.wait()
            if code:
                raise SandboxExecutionError(f"kubernetes_client_failed:{args[0]}:{code}")
            return output
        finally:
            if process.returncode is None:
                GVisorSandboxExecutor._kill(process)
                await process.wait()

    async def _get_pod(self, name: str) -> dict[str, Any]:
        output = await self._command("get", "pod", name, "-o", "json")
        try:
            pod = json.loads(output)
        except (ValueError, UnicodeDecodeError, RecursionError) as exc:
            raise SandboxExecutionError("kubernetes_pod_invalid_json") from exc
        if not isinstance(pod, dict):
            raise SandboxExecutionError("kubernetes_pod_invalid_json")
        return pod

    async def _delete_pod(self, name: str, uid: str) -> None:
        options = json.dumps({
            "apiVersion": "v1", "kind": "DeleteOptions", "preconditions": {"uid": uid},
        }, separators=(",", ":")).encode()
        path = f"/api/v1/namespaces/{self.namespace}/pods/{name}"
        output = await self._command("delete", "--raw", path, "-f", "-", data=options)
        try:
            response = json.loads(output)
        except (ValueError, UnicodeDecodeError, RecursionError) as exc:
            raise SandboxExecutionError("kubernetes_delete_response_invalid") from exc
        if not isinstance(response, dict):
            raise SandboxExecutionError("kubernetes_delete_response_invalid")
        if response.get("kind") == "Status" and response.get("status") == "Success":
            details = response.get("details")
            if details is not None and (
                not isinstance(details, dict)
                or ("uid" in details and details["uid"] != uid)
                or ("name" in details and details["name"] != name)
            ):
                raise SandboxExecutionError("kubernetes_delete_response_invalid")
        elif response.get("kind") == "Pod":
            metadata = response.get("metadata")
            if (
                not isinstance(metadata, dict) or metadata.get("uid") != uid
                or metadata.get("name") != name or metadata.get("namespace") != self.namespace
            ):
                raise SandboxExecutionError("kubernetes_delete_response_invalid")
        else:
            raise SandboxExecutionError("kubernetes_delete_response_invalid")

    async def execute(self, spec: Any, payload: dict[str, Any], _handler: Any = None) -> Any:
        if (
            spec.sandbox_image != self.evaluator_image
            or spec.sandbox_entrypoint != "services.model_sandbox_runner:predict"
            or spec.sandbox_secret_environment != {}
            or spec.sandbox_cpu_limit != 1 or spec.sandbox_memory_limit_mb != 1024
            or spec.sandbox_disk_limit_mb != 64
            or type(spec.max_output_bytes) is not int or not 1 <= spec.max_output_bytes <= _MAX_RESULT
            or not isinstance(payload, dict) or set(payload) != {"model", "features"}
        ):
            raise SandboxExecutionError("invalid_kubernetes_inference_request")
        try:
            request = json.dumps(
                {"payload": payload, "environment": {}}, separators=(",", ":"), allow_nan=False,
            ).encode("utf-8") + b"\n"
        except (TypeError, ValueError, UnicodeEncodeError) as exc:
            raise SandboxExecutionError("invalid_kubernetes_inference_request") from exc
        if len(request) > MAX_REQUEST_BYTES:
            raise SandboxExecutionError("kubernetes_inference_request_too_large")
        return await asyncio.wait_for(self._execute(request, spec.max_output_bytes), timeout=120)

    async def _execute(self, request: bytes, max_output: int) -> Any:
        from services.kubernetes_model_evaluation import build_inference_pod

        name = "aegis-eval-" + uuid.uuid4().hex
        expected = build_inference_pod(
            name=name, namespace=self.namespace, service_account=self.service_account,
            runtime_class=self.runtime_class, evaluator_image=self.evaluator_image, policy=self.policy,
        )
        uid = None
        create_started = False
        try:
            create_started = True
            output = await self._command(
                "create", "-f", "-", "-o", "json",
                data=json.dumps(expected, separators=(",", ":")).encode(),
            )
            try:
                created = json.loads(output)
            except (ValueError, UnicodeDecodeError, RecursionError) as exc:
                raise SandboxExecutionError("kubernetes_pod_invalid_json") from exc
            metadata = created.get("metadata") if isinstance(created, dict) else None
            if (
                not isinstance(metadata, dict) or metadata.get("name") != name
                or metadata.get("namespace") != self.namespace
                or not isinstance(metadata.get("uid"), str) or not 1 <= len(metadata["uid"]) <= 128
            ):
                raise SandboxExecutionError("kubernetes_pod_identity_changed")
            uid = metadata["uid"]
            _check_pod(created, expected, uid)
            await self._command("wait", "--for=condition=Ready", "--timeout=90s", f"pod/{name}")
            pod = await self._get_pod(name)
            _check_pod(pod, expected, uid)
            phase, state = _status(pod, self.policy.evaluator_image_sha256)
            if (
                phase != "Running" or not isinstance(state.get("running"), dict)
                or pod["status"]["containerStatuses"][0].get("ready") is not True
            ):
                raise SandboxExecutionError("kubernetes_pod_not_running")
            output = await self._command(
                "attach", name, "--stdin", "--quiet", "--container=inference",
                data=request, max_output=max_output, keep_stdin_open=True,
            )
            while True:
                pod = await self._get_pod(name)
                _check_pod(pod, expected, uid)
                phase, state = _status(pod, self.policy.evaluator_image_sha256)
                if phase in ("Succeeded", "Failed"):
                    terminated = state.get("terminated")
                    if (
                        phase != "Succeeded" or not isinstance(terminated, dict)
                        or type(terminated.get("exitCode")) is not int or terminated["exitCode"] != 0
                    ):
                        raise SandboxExecutionError("kubernetes_inference_failed")
                    break
                await asyncio.sleep(0.25)
            result, _usage = parse_sandbox_response(output)
            return KubernetesInferenceResult(
                predictions=result["predictions"],
                evidence=self._execution_evidence(pod, uid),
            )
        finally:
            if uid is not None:
                had_error = sys.exc_info()[0] is not None
                try:
                    await asyncio.wait_for(self._delete_pod(name, uid), timeout=5)
                except (SandboxExecutionError, asyncio.CancelledError, asyncio.TimeoutError):
                    logger.exception(
                        "kubernetes_inference_cleanup_failed namespace=%s pod=%s", self.namespace, name,
                    )
                    if not had_error:
                        raise
            elif create_started:
                logger.warning(
                    "kubernetes_inference_creation_uncertain namespace=%s pod=%s", self.namespace, name,
                )

    def _execution_evidence(self, pod: dict[str, Any], uid: str) -> KubernetesExecutionEvidence:
        metadata, spec, status = pod["metadata"], pod["spec"], pod["status"]
        phase, state = _status(pod, self.policy.evaluator_image_sha256)
        container = status["containerStatuses"][0]
        terminated = state.get("terminated")
        if (
            phase != "Succeeded" or not isinstance(terminated, dict)
            or type(terminated.get("exitCode")) is not int or terminated["exitCode"] != 0
            or not isinstance(spec.get("nodeName"), str) or not spec["nodeName"]
            or not isinstance(container.get("containerID"), str) or not container["containerID"]
            or metadata.get("uid") != uid
        ):
            raise SandboxExecutionError("kubernetes_execution_evidence_invalid")
        started = _timestamp(terminated.get("startedAt"))
        finished = _timestamp(terminated.get("finishedAt"))
        if started > finished:
            raise SandboxExecutionError("kubernetes_execution_evidence_invalid")
        return KubernetesExecutionEvidence(
            namespace=self.namespace,
            pod_uid=uid,
            runtime_class=self.runtime_class,
            node_name=spec["nodeName"],
            image_id=container["imageID"],
            container_id=container["containerID"],
            started_at=started,
            finished_at=finished,
        )
