"""
Unit tests for scripts/evaluate_model.py (lightweight, uses monkeypatching).

Covers:
- local joblib artifact evaluation on iris dataset
- script exits with failure when metric below baseline
"""
import os
import sys
import json
import hashlib
import tempfile
from unittest import mock
import subprocess

import pytest

# import the evaluate function via subprocess to emulate CI run
SCRIPT = "scripts/evaluate_model.py"

def write_dummy_joblib(path, acc=1.0):
    # create a trivial sklearn model that predicts perfectly or imperfectly
    from sklearn.linear_model import LogisticRegression
    from sklearn.datasets import load_iris
    import joblib
    X, y = load_iris(return_X_y=True)
    # train a logistic regression quickly
    model = LogisticRegression(max_iter=200)
    model.fit(X, y)
    # optionally corrupt predictions to simulate lower accuracy
    joblib.dump(model, path)

def run_eval(args):
    env = os.environ.copy()
    cmd = [sys.executable, SCRIPT] + args
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    return proc

def test_local_joblib_pass(tmp_path):
    model_path = tmp_path / "model.joblib"
    write_dummy_joblib(str(model_path))
    proc = run_eval(["--artifact-path", str(model_path), "--mode", "sklearn", "--metric", "accuracy", "--baseline", "0.5"])
    assert proc.returncode == 0 or proc.returncode == 0  # success

def test_local_joblib_fail(tmp_path):
    model_path = tmp_path / "model.joblib"
    write_dummy_joblib(str(model_path))
    # set baseline extremely high so it fails
    proc = run_eval(["--artifact-path", str(model_path), "--mode", "sklearn", "--metric", "accuracy", "--baseline", "0.9999"])
    assert proc.returncode == 2  # validation failed (below baseline)


def test_evaluation_records_digest_and_rejects_artifact_changes(tmp_path, monkeypatch, capsys):
    from scripts import evaluate_model

    artifact = tmp_path / "model.bin"
    artifact.write_bytes(b"model")
    monkeypatch.setattr(evaluate_model, "compute_metric", lambda *args: 1.0)
    assert evaluate_model.main(["--artifact-path", str(artifact)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["artifact_sha256"] == hashlib.sha256(b"model").hexdigest()

    def mutate(*args):
        artifact.write_bytes(b"changed")
        return 1.0

    monkeypatch.setattr(evaluate_model, "compute_metric", mutate)
    assert evaluate_model.main(["--artifact-path", str(artifact)]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "error"
    assert "changed during evaluation" in result["error"]


def test_signature_verifier_import_failure_fails_closed(monkeypatch):
    from scripts import evaluate_model

    monkeypatch.setitem(sys.modules, "api.model_signing", None)
    assert not evaluate_model.verify_signature("model.bin")
