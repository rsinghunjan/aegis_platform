import asyncio
import base64
import hashlib
import json

import pytest

from agentic.oci_sandbox import SandboxExecutionError
from services.isolated_model_evaluation import IsolatedEvaluationError, evaluate_classifier
from services.kubernetes_model_supervisor import KubernetesModelSupervisor
from services.model_evaluation_evidence import EvaluationPolicy, MetricRequirement


MODEL = b"synthetic model"
DATASET = json.dumps({
    "features": [[1], [2]], "labels": ["low", "high"],
    "classes": ["low", "high"], "slices": {"overall": [0, 1]},
}, separators=(",", ":")).encode()
IMAGE_DIGEST = "b" * 64
IMAGE = "registry.example/evaluator@sha256:" + IMAGE_DIGEST


@pytest.fixture
def policy():
    return EvaluationPolicy(
        tenant_id="tenant-a", model_name="classifier",
        dataset_sha256=hashlib.sha256(DATASET).hexdigest(),
        evaluator_image_sha256=IMAGE_DIGEST,
        signing_key_arn="arn:aws:kms:us-east-1:123456789012:key/example",
        kubernetes_namespace="tenant-a-evaluation",
        kubernetes_runtime_class="gvisor",
        max_age_seconds=3600,
        metrics=(MetricRequirement("accuracy", "overall", "minimum", "0.5", 2),),
    )


@pytest.fixture
def supervisor(tmp_path, monkeypatch, policy):
    client = tmp_path / "kubectl"
    client.write_text("""#!/usr/bin/env python3
import json
import os
import pathlib
import sys
import time
from datetime import datetime, timezone, timedelta

root = pathlib.Path(os.environ["FAKE_KUBE_STATE"])
mode = os.environ.get("FAKE_KUBE_MODE", "")
args = sys.argv[6:]
with (root / "commands").open("a") as out:
    out.write(json.dumps(args) + "\\n")
pod_file = root / "pod.json"
uid = "11111111-1111-1111-1111-111111111111"
if args[0] == "create":
    pod = json.load(sys.stdin)
    pod["metadata"]["uid"] = uid
    for field in ("hostNetwork", "hostPID", "hostIPC"):
        pod["spec"].pop(field)
    pod["spec"]["containers"][0].pop("tty")
    if mode == "inject_env":
        pod["spec"]["containers"][0]["env"] = [{"name": "TOKEN", "value": "injected"}]
    if mode == "inject_volume":
        pod["spec"]["containers"][0]["volumeMounts"][0]["subPath"] = "other"
    if mode == "extra_volume":
        pod["spec"]["volumes"].append({"name": "injected", "secret": {"secretName": "credential"}})
    if mode == "extra_mount":
        pod["spec"]["containers"][0]["volumeMounts"].append({
            "name": "injected", "mountPath": "/var/run/secrets",
        })
    if mode == "sidecar":
        pod["spec"]["containers"].append({"name": "sidecar", "image": "untrusted"})
    if mode == "host_network":
        pod["spec"]["hostNetwork"] = True
    pod_file.write_text(json.dumps(pod))
    (root / "created.json").write_text(json.dumps(pod))
    if mode == "create_uncertain":
        sys.exit(1)
    print(json.dumps(pod))
elif args[0] == "wait":
    pass
elif args[0] == "get":
    pod = json.loads(pod_file.read_text())
    if mode == "wrong_uid":
        pod["metadata"]["uid"] = "different"
    digest = pod["spec"]["containers"][0]["image"].split("@sha256:")[1]
    if mode == "wrong_image":
        digest = "c" * 64
    completed = (root / "attached").exists()
    failed = mode == "failed"
    now = datetime.now(timezone.utc)
    state = {"terminated": {
        "exitCode": 1 if failed else 0,
        "startedAt": (now - timedelta(seconds=1)).isoformat().replace("+00:00", "Z"),
        "finishedAt": now.isoformat().replace("+00:00", "Z"),
    }} if completed else {"running": {}}
    pod["spec"]["nodeName"] = "worker-a"
    pod["status"] = {
        "phase": ("Failed" if failed else "Succeeded") if completed else "Running",
        "containerStatuses": [{
            "name": "inference", "restartCount": 0, "ready": not completed,
            "imageID": "registry.example/evaluator@sha256:" + digest,
            "containerID": "containerd://test", "state": state,
        }],
    }
    print(json.dumps(pod))
elif args[0] == "attach":
    frame = sys.stdin.buffer.readline()
    (root / "request.json").write_bytes(frame)
    (root / "attached").write_text("yes")
    if mode == "hang":
        time.sleep(60)
    if mode == "oversized":
        sys.stdout.write("x" * (1024 * 1024 + 1))
    elif mode == "duplicate_output":
        print('{"result":{"predictions":["low","high"],"predictions":["low","high"]},"resource_usage":{"cpu_seconds":0,"memory_peak_bytes":0,"disk_used_bytes":0}}')
    else:
        print(json.dumps({
            "result": {"predictions": ["low", "high"]},
            "resource_usage": {"cpu_seconds": 0.1, "memory_peak_bytes": 100, "disk_used_bytes": 0},
        }))
elif args[0] == "delete":
    options = json.load(sys.stdin)
    (root / "delete.json").write_text(json.dumps(options))
    if mode == "delete_fails" or options["preconditions"]["uid"] != uid:
        sys.exit(1)
    if mode == "delete_invalid_response":
        print("{}")
        sys.exit(0)
    if mode == "delete_wrong_uid":
        print('{"kind":"Status","status":"Success","details":{"uid":"different"}}')
        sys.exit(0)
    pod_file.unlink()
    print('{"kind":"Status","status":"Success"}')
else:
    sys.exit(1)
""")
    client.chmod(0o700)
    monkeypatch.setenv("FAKE_KUBE_STATE", str(tmp_path))
    return KubernetesModelSupervisor(
        namespace="tenant-a-evaluation", service_account="model-evaluator",
        runtime_class="gvisor", evaluator_image=IMAGE, policy=policy,
        context="approved-cluster", kubectl=str(client),
    )


def _evaluate(supervisor, policy):
    return evaluate_classifier(
        model_bytes=MODEL, dataset_bytes=DATASET,
        artifact_sha256=hashlib.sha256(MODEL).hexdigest(),
        policy=policy, evaluator_image=IMAGE, executor=supervisor,
    )


def test_streams_inference_and_scores_outside_pod(supervisor, policy, tmp_path):
    result = asyncio.run(_evaluate(supervisor, policy))
    assert json.loads(result.report_bytes)["metrics"][0]["value"] == 1
    request = json.loads((tmp_path / "request.json").read_text())
    assert set(request["payload"]) == {"model", "features"}
    assert request["environment"] == {}
    assert request["payload"]["features"] == [[1.0], [2.0]]
    created = (tmp_path / "created.json").read_text()
    assert base64.b64encode(MODEL).decode() not in created
    assert '"features"' not in created and '"labels"' not in created
    commands = [json.loads(line) for line in (tmp_path / "commands").read_text().splitlines()]
    assert [command[0] for command in commands] == ["create", "wait", "get", "attach", "get", "delete"]
    assert all("synthetic model" not in " ".join(command) for command in commands)
    assert json.loads((tmp_path / "delete.json").read_text())["preconditions"]["uid"] == (
        "11111111-1111-1111-1111-111111111111"
    )
    assert not (tmp_path / "pod.json").exists()


@pytest.mark.parametrize(("mode", "error"), [
    ("inject_env", "kubernetes_pod_spec_changed"),
    ("inject_volume", "kubernetes_pod_spec_changed"),
    ("extra_volume", "kubernetes_pod_spec_changed"),
    ("extra_mount", "kubernetes_pod_spec_changed"),
    ("sidecar", "kubernetes_pod_spec_changed"),
    ("host_network", "kubernetes_pod_spec_changed"),
    ("wrong_uid", "kubernetes_pod_identity_changed"),
    ("wrong_image", "kubernetes_pod_status_invalid"),
    ("failed", "kubernetes_inference_failed"),
    ("oversized", "sandbox_output_too_large"),
    ("duplicate_output", "sandbox_output_not_json"),
])
def test_rejects_bad_pod_or_output_and_cleans_up(supervisor, policy, tmp_path, monkeypatch, mode, error):
    monkeypatch.setenv("FAKE_KUBE_MODE", mode)
    with pytest.raises(SandboxExecutionError, match=error):
        asyncio.run(_evaluate(supervisor, policy))
    assert (tmp_path / "delete.json").exists()
    assert not (tmp_path / "pod.json").exists()
    if mode in {
        "inject_env", "inject_volume", "extra_volume", "extra_mount", "sidecar",
        "host_network", "wrong_uid", "wrong_image",
    }:
        assert not (tmp_path / "request.json").exists()


@pytest.mark.parametrize(("mode", "error"), [
    ("delete_fails", "kubernetes_client_failed:delete"),
    ("delete_invalid_response", "kubernetes_delete_response_invalid"),
    ("delete_wrong_uid", "kubernetes_delete_response_invalid"),
])
def test_cleanup_failure_is_not_reported_as_success(supervisor, policy, monkeypatch, mode, error):
    monkeypatch.setenv("FAKE_KUBE_MODE", mode)
    with pytest.raises(SandboxExecutionError, match=error):
        asyncio.run(_evaluate(supervisor, policy))


def test_uncertain_creation_does_not_delete_a_pod_without_a_uid(supervisor, policy, tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("FAKE_KUBE_MODE", "create_uncertain")
    with pytest.raises(SandboxExecutionError, match="kubernetes_client_failed:create"):
        asyncio.run(_evaluate(supervisor, policy))
    assert (tmp_path / "pod.json").exists()
    assert not (tmp_path / "delete.json").exists()
    assert "kubernetes_inference_creation_uncertain" in caplog.text


def test_cancellation_deletes_the_created_pod(supervisor, policy, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_KUBE_MODE", "hang")

    async def cancel_after_attach():
        task = asyncio.create_task(_evaluate(supervisor, policy))
        try:
            for _ in range(500):
                if (tmp_path / "attached").exists():
                    break
                await asyncio.sleep(0.01)
            else:
                pytest.fail("inference did not attach")
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    asyncio.run(cancel_after_attach())
    assert (tmp_path / "delete.json").exists()
    assert not (tmp_path / "pod.json").exists()


def test_supervisor_policy_must_match_evaluation(supervisor, policy):
    from dataclasses import replace

    with pytest.raises(IsolatedEvaluationError, match="policy mismatch"):
        asyncio.run(_evaluate(supervisor, replace(policy, max_age_seconds=10)))
