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


@pytest.mark.parametrize(
    ("metric", "score", "baseline", "tolerance", "status"),
    [
        ("accuracy", 0.8, 0.9, 0.1, "passed"),
        ("accuracy", 0.79, 0.9, 0.1, "failed"),
        ("rmse", 1.1, 1.0, 0.1, "passed"),
        ("rmse", 1.11, 1.0, 0.1, "failed"),
    ],
)
def test_metric_threshold_direction(tmp_path, monkeypatch, capsys, metric, score, baseline, tolerance, status):
    from scripts import evaluate_model

    artifact = tmp_path / "model.bin"
    artifact.write_bytes(b"model")
    monkeypatch.setattr(evaluate_model, "compute_metric", lambda *_args: score)
    code = evaluate_model.main([
        "--artifact-path", str(artifact), "--metric", metric,
        "--baseline", str(baseline), "--tolerance", str(tolerance),
    ])
    assert code == (0 if status == "passed" else 2)
    assert json.loads(capsys.readouterr().out)["status"] == status


@pytest.mark.parametrize(
    "args",
    [
        ["--metric", "unknown"],
        ["--baseline", "nan"],
        ["--tolerance", "inf"],
        ["--tolerance", "-1"],
    ],
)
def test_invalid_evaluation_parameters_fail_before_loading_model(tmp_path, monkeypatch, capsys, args):
    from scripts import evaluate_model

    artifact = tmp_path / "model.bin"
    artifact.write_bytes(b"model")
    monkeypatch.setattr(
        evaluate_model, "compute_metric",
        lambda *_args: pytest.fail("invalid inputs must not load a model"),
    )
    assert evaluate_model.main(["--artifact-path", str(artifact), *args]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "error"


def test_nonfinite_score_and_placeholder_torch_evaluation_fail_closed(tmp_path, monkeypatch, capsys):
    from scripts import evaluate_model

    artifact = tmp_path / "model.bin"
    artifact.write_bytes(b"model")
    monkeypatch.setattr(evaluate_model, "compute_metric", lambda *_args: float("nan"))
    assert evaluate_model.main(["--artifact-path", str(artifact)]) == 1
    assert json.loads(capsys.readouterr().out)["status"] == "error"
    with pytest.raises(ValueError, match="real labeled evaluation"):
        evaluate_model.evaluate_torch(str(artifact), None, "label", "accuracy")
    monkeypatch.setattr(
        evaluate_model, "download_mlflow_artifact",
        lambda *_args: pytest.fail("disabled Torch evaluation must not fetch artifacts"),
    )
    assert evaluate_model.main([
        "--mode", "torch", "--mlflow-run-id", "run", "--mlflow-artifact-path", "model",
    ]) == 1
    assert json.loads(capsys.readouterr().out)["status"] == "error"


def test_synthetic_reference_trains_and_evaluates_held_out_data(tmp_path):
    import joblib
    import pandas as pd
    from sklearn.dummy import DummyClassifier

    model_path = tmp_path / "model.joblib"
    trained = subprocess.run(
        [sys.executable, "examples/synthetic_classifier/train.py", "--output", str(model_path)],
        capture_output=True, text=True,
    )
    assert trained.returncode == 0, trained.stderr
    args = [
        "--artifact-path", str(model_path), "--mode", "sklearn", "--metric", "accuracy",
        "--baseline", "0.90", "--test-data", "examples/synthetic_classifier/evaluation.csv",
    ]
    evaluated = run_eval(args)
    assert evaluated.returncode == 0, evaluated.stderr
    result = json.loads(evaluated.stdout)
    assert result["status"] == "passed"
    assert result["score"] >= 0.90
    assert result["artifact_sha256"] == hashlib.sha256(model_path.read_bytes()).hexdigest()

    data = pd.read_csv("examples/synthetic_classifier/train.csv")
    held_out = pd.read_csv("examples/synthetic_classifier/evaluation.csv")
    assert set(zip(data.feature_a, data.feature_b)).isdisjoint(
        zip(held_out.feature_a, held_out.feature_b)
    )
    for frame in (data, held_out):
        assert (frame.label == (frame.feature_a + frame.feature_b > 0).astype(int)).all()

    original = model_path.read_bytes()
    duplicate = subprocess.run(
        [sys.executable, "examples/synthetic_classifier/train.py", "--output", str(model_path)],
        capture_output=True, text=True,
    )
    assert duplicate.returncode != 0
    assert model_path.read_bytes() == original

    weak_model = DummyClassifier(strategy="constant", constant=0).fit(
        data[["feature_a", "feature_b"]], data["label"]
    )
    joblib.dump(weak_model, model_path)
    rejected = run_eval(args)
    assert rejected.returncode == 2, rejected.stderr
    assert json.loads(rejected.stdout)["status"] == "failed"
