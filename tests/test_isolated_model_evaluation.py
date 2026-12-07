import asyncio
import base64
import hashlib
import io
import json
import os
import subprocess
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pytest
from sklearn.dummy import DummyClassifier

from aegis_signing.kms_attestation import KMSAttestation
from agentic.oci_sandbox import GVisorSandboxExecutor
from services.isolated_model_evaluation import IsolatedEvaluationError, evaluate_classifier
from services.kubernetes_model_evaluation import build_inference_pod
from services.model_evaluation_evidence import (
    PREDICATE_TYPE, STATEMENT_TYPE, EvaluationPolicy, MetricRequirement, validate_evaluation_claims,
)


KEY_ARN = "arn:aws:kms:us-east-1:123456789012:key/12345678-1234-1234-1234-123456789abc"
IMAGE_DIGEST = "b" * 64
IMAGE = "registry.example/aegis-evaluator@sha256:" + IMAGE_DIGEST
MODEL = b"untrusted model bytes"


def encode(value):
    return json.dumps(value, separators=(",", ":"), sort_keys=True).encode()


@pytest.fixture
def dataset():
    return {
        "features": [[1.0, 3], [2.0, 4], [3.0, 5]],
        "labels": ["low", "high", "high"],
        "classes": ["low", "high"],
        "slices": {"overall": [0, 1, 2], "critical": [1, 2]},
    }


def policy_for(data):
    return EvaluationPolicy(
        tenant_id="tenant-a", model_name="incident-priority",
        dataset_sha256=hashlib.sha256(data).hexdigest(),
        evaluator_image_sha256=IMAGE_DIGEST, signing_key_arn=KEY_ARN,
        kubernetes_namespace="tenant-a-evaluation", kubernetes_runtime_class="gvisor",
        max_age_seconds=3600,
        metrics=(
            MetricRequirement("accuracy", "overall", "minimum", "0.66", 3),
            MetricRequirement("accuracy", "critical", "minimum", "0.50", 2),
        ),
    )


class CapturingSandbox(GVisorSandboxExecutor):
    def __init__(self, result):
        super().__init__()
        self.result = result
        self.calls = []

    async def execute(self, spec, payload, _handler=None):
        self.calls.append((spec, payload))
        return self.result


def run_evaluation(data, sandbox, *, model=MODEL, policy=None, image=IMAGE, artifact_sha256=None):
    return asyncio.run(evaluate_classifier(
        model_bytes=model, dataset_bytes=data,
        artifact_sha256=artifact_sha256 or hashlib.sha256(model).hexdigest(),
        policy=policy or policy_for(data), evaluator_image=image, executor=sandbox,
    ))


def test_model_receives_only_features_and_report_is_scored_outside_sandbox(dataset):
    data = encode(dataset)
    sandbox = CapturingSandbox({"predictions": ["low", "low", "high"]})
    result = run_evaluation(data, sandbox)
    spec, payload = sandbox.calls[0]
    assert set(payload) == {"model", "features"}
    assert base64.b64decode(payload["model"]) == MODEL
    assert payload["features"] == [[1.0, 3.0], [2.0, 4.0], [3.0, 5.0]]
    assert spec.sandbox_secret_environment == {}
    assert spec.sandbox_entrypoint == "services.model_sandbox_runner:predict"
    assert spec.sandbox_image == IMAGE
    report = json.loads(result.report_bytes)
    assert report == {"metrics": [
        {"name": "accuracy", "slice": "overall", "value": 0.666666666666, "samples": 3},
        {"name": "accuracy", "slice": "critical", "value": 0.5, "samples": 2},
    ]}
    assert result.artifact_sha256 == hashlib.sha256(MODEL).hexdigest()
    assert result.dataset_sha256 == hashlib.sha256(data).hexdigest()


def test_report_is_compatible_with_signed_evidence_validator(dataset, monkeypatch):
    data = encode(dataset)
    policy = policy_for(data)
    result = run_evaluation(data, CapturingSandbox({"predictions": ["low", "low", "high"]}), policy=policy)
    now = datetime(2026, 12, 7, tzinfo=timezone.utc)
    statement = {
        "_type": STATEMENT_TYPE,
        "subject": [{"name": policy.model_name, "digest": {"sha256": result.artifact_sha256}}],
        "predicateType": PREDICATE_TYPE,
        "predicate": {
            "tenant_id": policy.tenant_id, "dataset_sha256": result.dataset_sha256,
            "evaluator_image_sha256": policy.evaluator_image_sha256,
            "policy_sha256": policy.sha256(), "run_id": "run-1",
            "report_sha256": hashlib.sha256(result.report_bytes).hexdigest(),
            "completed_at": "2026-12-07T00:00:01Z",
            "execution": {
                "namespace": policy.kubernetes_namespace,
                "pod_uid": "11111111-1111-1111-1111-111111111111",
                "runtime_class": policy.kubernetes_runtime_class,
                "node_name": "worker-a",
                "image_id": IMAGE,
                "container_id": "containerd://test",
                "started_at": "2026-12-07T00:00:00Z",
                "finished_at": "2026-12-07T00:00:01Z",
            },
        },
    }
    verifier = KMSAttestation(object(), KEY_ARN)
    monkeypatch.setattr(verifier, "verify", lambda _envelope: encode(statement))
    claims = validate_evaluation_claims(
        {}, result.report_bytes, artifact_sha256=result.artifact_sha256,
        policy=policy, verifier=verifier, now=now.replace(second=1),
    )
    assert claims.report_sha256 == hashlib.sha256(result.report_bytes).hexdigest()


@pytest.mark.parametrize(("overrides", "error"), [
    ({"artifact_sha256": "a" * 64}, "artifact digest mismatch"),
    ({"image": "registry.example/evaluator:latest"}, "image digest mismatch"),
    ({"image": "registry.example/evaluator@sha256:" + "c" * 64}, "image digest mismatch"),
])
def test_invalid_artifact_or_unpinned_image_fails_before_sandbox(dataset, overrides, error):
    data = encode(dataset)
    sandbox = CapturingSandbox({"predictions": ["low", "low", "high"]})
    with pytest.raises(IsolatedEvaluationError, match=error):
        run_evaluation(data, sandbox, **overrides)
    assert not sandbox.calls


def test_mismatched_dataset_and_non_gvisor_executor_fail_closed(dataset):
    data = encode(dataset)
    sandbox = CapturingSandbox({"predictions": ["low", "low", "high"]})
    with pytest.raises(IsolatedEvaluationError, match="dataset digest mismatch"):
        run_evaluation(data + b" ", sandbox, policy=policy_for(data))
    sandbox.runtime = "runc"
    with pytest.raises(IsolatedEvaluationError, match="gVisor sandbox"):
        run_evaluation(data, sandbox)
    assert not sandbox.calls


@pytest.mark.parametrize("data", [
    b"",
    b"x" * (1024 * 1024 + 1),
    b'{"features":[],"features":[],"labels":[],"classes":[],"slices":{}}',
])
def test_invalid_dataset_bytes_are_rejected_before_inference(data):
    sandbox = CapturingSandbox({})
    with pytest.raises(IsolatedEvaluationError):
        run_evaluation(data, sandbox)
    assert not sandbox.calls


@pytest.mark.parametrize("mutate", [
    lambda data: data["features"][0].append(99),
    lambda data: data["features"][0].__setitem__(0, True),
    lambda data: data["labels"].__setitem__(0, "unknown"),
    lambda data: data["slices"]["overall"].append(0),
    lambda data: data["slices"]["critical"].append(4),
    lambda data: data["classes"].append("low"),
    lambda data: data["features"][0].__setitem__(0, 9007199254740993),
])
def test_invalid_dataset_fails_before_running_model(dataset, mutate):
    mutate(dataset)
    data = encode(dataset)
    sandbox = CapturingSandbox({"predictions": ["low", "low", "high"]})
    with pytest.raises(IsolatedEvaluationError):
        run_evaluation(data, sandbox)
    assert not sandbox.calls


def test_unsupported_metrics_and_missing_samples_fail_before_inference(dataset):
    data = encode(dataset)
    sandbox = CapturingSandbox({"predictions": ["low", "low", "high"]})
    policy = policy_for(data)
    for metric in (
        MetricRequirement("recall", "overall", "minimum", "0.9", 1),
        MetricRequirement("accuracy", "missing", "minimum", "0.9", 1),
        MetricRequirement("accuracy", "overall", "minimum", "0.9", 4),
    ):
        with pytest.raises(IsolatedEvaluationError, match="unsupported or insufficient"):
            run_evaluation(data, sandbox, policy=replace(policy, metrics=(metric,)))
    assert not sandbox.calls


def test_timed_out_model_is_cancelled(dataset, monkeypatch):
    class SleepingSandbox(GVisorSandboxExecutor):
        cancelled = False

        async def execute(self, *_args, **_kwargs):
            try:
                await asyncio.sleep(10)
            finally:
                self.cancelled = True

    original_wait_for = asyncio.wait_for

    async def short_wait_for(coroutine, timeout):
        return await original_wait_for(coroutine, timeout=0.01)

    monkeypatch.setattr("services.isolated_model_evaluation.asyncio.wait_for", short_wait_for)
    sandbox = SleepingSandbox()
    with pytest.raises(IsolatedEvaluationError, match="timed out"):
        run_evaluation(encode(dataset), sandbox)
    assert sandbox.cancelled


@pytest.mark.parametrize("output", [
    {"predictions": ["low", "high"]},
    {"predictions": ["low", "high", "unknown"]},
    {"predictions": ["low", "high", True]},
    {"predictions": ["low", "high", "high"], "extra": "data"},
    {"predictions": "not a list"},
])
def test_invalid_predictions_fail_closed(dataset, output):
    data = encode(dataset)
    with pytest.raises(IsolatedEvaluationError, match="invalid sandbox predictions"):
        run_evaluation(data, CapturingSandbox(output))


def test_sandbox_runner_loads_a_locally_generated_benign_model(tmp_path):
    model = DummyClassifier(strategy="constant", constant="high").fit([[1], [2]], ["low", "high"])
    buffer = io.BytesIO()
    joblib.dump(model, buffer)
    request = {
        "payload": {"model": base64.b64encode(buffer.getvalue()).decode(), "features": [[1.0], [3.0]]},
        "environment": {},
    }
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-m", "agentic.sandbox_runner", "services.model_sandbox_runner:predict"],
        input=encode(request), capture_output=True, check=True, timeout=30,
        env={"PATH": os.environ.get("PATH", ""), "PYTHONPATH": str(root), "HOME": str(tmp_path),
             "PYTHONDONTWRITEBYTECODE": "1", "OPENBLAS_NUM_THREADS": "1"},
    )
    assert json.loads(result.stdout)["result"] == {"predictions": ["high", "high"]}


def test_kubernetes_runner_responds_without_waiting_for_stdin_to_close(tmp_path):
    model = DummyClassifier(strategy="constant", constant="high").fit([[1], [2]], ["low", "high"])
    buffer = io.BytesIO()
    joblib.dump(model, buffer)
    request = {
        "payload": {"model": base64.b64encode(buffer.getvalue()).decode(), "features": [[1.0], [3.0]]},
        "environment": {},
    }
    root = Path(__file__).resolve().parents[1]
    with subprocess.Popen(
        [sys.executable, "-m", "services.kubernetes_model_sandbox_runner"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        env={"PATH": os.environ.get("PATH", ""), "PYTHONPATH": str(root), "HOME": str(tmp_path),
             "PYTHONDONTWRITEBYTECODE": "1", "OPENBLAS_NUM_THREADS": "1"},
    ) as process:
        try:
            process.stdin.write(encode(request) + b"\n")
            process.stdin.flush()
            assert process.wait(timeout=30) == 0, process.stderr.read().decode()
            assert json.loads(process.stdout.read())["result"] == {"predictions": ["high", "high"]}
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()


@pytest.mark.parametrize("frame", [
    b'{"payload":{"model":"","features":[]},"environment":{}}',
    b'{"payload":{"model":"","features":[]},"environment":{"TOKEN":"secret"}}\n',
    b'{"payload":{"model":"","features":[],"labels":[]},"environment":{}}\n',
    b'{"payload":{"model":"","features":[]},"environment":{},"environment":{}}\n',
    b'{"payload":{"model":"","features":[NaN]},"environment":{}}\n',
    b"\xff\n",
    pytest.param(b"x" * (16 * 1024 * 1024) + b"\n", id="oversized"),
])
def test_kubernetes_runner_rejects_invalid_frames_before_loading_model(tmp_path, frame):
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, "-m", "services.kubernetes_model_sandbox_runner"],
        input=frame, capture_output=True, timeout=30,
        env={"PATH": os.environ.get("PATH", ""), "PYTHONPATH": str(root), "HOME": str(tmp_path),
             "PYTHONDONTWRITEBYTECODE": "1"},
    )
    assert result.returncode != 0
    assert b"invalid inference request" in result.stderr


def test_kubernetes_pod_preparation_preserves_inference_boundary(dataset):
    pod = build_inference_pod(
        name="evaluation-run-1", namespace="tenant-a-evaluation",
        service_account="model-evaluator", runtime_class="gvisor",
        evaluator_image=IMAGE, policy=policy_for(encode(dataset)),
    )
    spec = pod["spec"]
    container, = spec["containers"]
    assert pod["metadata"] == {"name": "evaluation-run-1", "namespace": "tenant-a-evaluation"}
    assert spec["runtimeClassName"] == "gvisor"
    assert spec["serviceAccountName"] == "model-evaluator"
    assert spec["automountServiceAccountToken"] is False
    assert not spec["hostNetwork"] and not spec["hostPID"] and not spec["hostIPC"]
    assert spec["restartPolicy"] == "Never" and spec["activeDeadlineSeconds"] == 180
    assert spec["securityContext"]["runAsNonRoot"] is True
    assert container["image"] == IMAGE
    assert container["command"] == ["python", "-m", "services.kubernetes_model_sandbox_runner"]
    assert container["stdin"] and container["stdinOnce"] and not container["tty"]
    assert container["securityContext"] == {
        "allowPrivilegeEscalation": False, "readOnlyRootFilesystem": True,
        "capabilities": {"drop": ["ALL"]},
    }
    assert container["resources"]["limits"] == {"cpu": "1", "memory": "1Gi", "ephemeral-storage": "64Mi"}
    assert container["resources"]["requests"] == container["resources"]["limits"]
    assert spec["volumes"] == [{"name": "tmp", "emptyDir": {"medium": "Memory", "sizeLimit": "64Mi"}}]
    assert "env" not in container and "envFrom" not in container


@pytest.mark.parametrize("overrides", [
    {"name": "a" * 64},
    {"namespace": "tenant-a/other"},
    {"service_account": ""},
    {"runtime_class": "GVisor"},
    {"evaluator_image": "registry.example/evaluator:latest"},
    {"evaluator_image": "registry.example/evaluator@sha256:" + "c" * 64},
    {"policy": None},
])
def test_kubernetes_pod_preparation_rejects_invalid_configuration(dataset, overrides):
    config = {
        "name": "evaluation-run-1", "namespace": "tenant-a-evaluation",
        "service_account": "model-evaluator", "runtime_class": "gvisor",
        "evaluator_image": IMAGE, "policy": policy_for(encode(dataset)),
    }
    config.update(overrides)
    with pytest.raises(IsolatedEvaluationError):
        build_inference_pod(**config)
