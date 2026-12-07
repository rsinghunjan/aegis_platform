#!/usr/bin/env python
import argparse
import hashlib
import json
import logging
import math
import os
import sys
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logger = logging.getLogger(__name__)
TORCH_EVALUATION_UNAVAILABLE = (
    "Torch evaluation is unavailable until a real labeled evaluation is configured"
)


def download_s3_artifact(s3_url: str, dst_dir: str) -> str:
    import boto3

    if not s3_url.startswith("s3://"):
        raise ValueError("artifact path must start with s3://")
    bucket, separator, key = s3_url[5:].partition("/")
    if not separator or not bucket or not key:
        raise ValueError("S3 artifact path must include a bucket and key")
    destination = os.path.join(dst_dir, os.path.basename(key))
    boto3.client("s3").download_file(bucket, key, destination)
    return destination


def download_mlflow_artifact(run_id: str, artifact_path: str) -> str:
    from mlflow.tracking import MlflowClient

    return MlflowClient().download_artifacts(run_id, artifact_path)


def verify_signature(candidate_path: str) -> bool:
    try:
        from api.model_signing import verify_model_artifact
    except Exception:
        logger.exception("Model signature verifier is unavailable")
        return False
    try:
        return bool(verify_model_artifact(candidate_path))
    except Exception:
        logger.exception("Signature verification raised error")
        return False


def artifact_sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as artifact:
        for chunk in iter(lambda: artifact.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def evaluate_sklearn(
    model_file: str, test_csv: Optional[str], label_col: str, metric: str
) -> float:
    if metric not in {"accuracy", "rmse"}:
        raise ValueError(f"unsupported metric: {metric}")
    import joblib
    from sklearn.datasets import load_iris
    from sklearn.metrics import accuracy_score, mean_squared_error

    model = joblib.load(model_file)
    if test_csv:
        import pandas as pd

        dataframe = pd.read_csv(test_csv)
        if label_col not in dataframe.columns:
            raise ValueError(f"label column '{label_col}' not found in {test_csv}")
        labels = dataframe[label_col].values
        features = dataframe.drop(columns=[label_col]).values
    else:
        features, labels = load_iris(return_X_y=True)
    predictions = model.predict(features)
    if metric == "accuracy":
        return float(accuracy_score(labels, predictions))
    return math.sqrt(float(mean_squared_error(labels, predictions)))


def evaluate_torch(
    model_file: str, test_csv: Optional[str], label_col: str, metric: str
) -> float:
    raise ValueError(TORCH_EVALUATION_UNAVAILABLE)


def compute_metric(
    mode: str,
    artifact_file: str,
    test_data: Optional[str],
    label_col: str,
    metric: str,
) -> float:
    if mode == "sklearn":
        return evaluate_sklearn(artifact_file, test_data, label_col, metric)
    if mode == "torch":
        return evaluate_torch(artifact_file, test_data, label_col, metric)
    raise ValueError(f"unsupported evaluation mode: {mode}")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate a model artifact")
    parser.add_argument("--artifact-path")
    parser.add_argument("--mlflow-run-id", default="")
    parser.add_argument("--mlflow-artifact-path", default="")
    parser.add_argument("--mode", choices=("sklearn", "torch"), default="sklearn")
    parser.add_argument("--metric", default="accuracy")
    parser.add_argument("--baseline", type=float, default=0.0)
    parser.add_argument("--tolerance", type=float, default=0.0)
    parser.add_argument("--test-data")
    parser.add_argument("--label-col", default="label")
    parser.add_argument("--emit-json")
    parser.add_argument("--verify-signature", action="store_true")
    args = parser.parse_args(argv)

    result = {
        "status": "error",
        "mode": args.mode,
        "metric": args.metric,
        "baseline": args.baseline if math.isfinite(args.baseline) else None,
        "tolerance": args.tolerance if math.isfinite(args.tolerance) else None,
    }
    try:
        if args.metric not in {"accuracy", "rmse"}:
            raise ValueError(f"unsupported metric: {args.metric}")
        if not math.isfinite(args.baseline) or not math.isfinite(args.tolerance):
            raise ValueError("baseline and tolerance must be finite")
        if args.tolerance < 0:
            raise ValueError("tolerance must be non-negative")
        if args.mode == "torch":
            raise ValueError(TORCH_EVALUATION_UNAVAILABLE)
        if args.mlflow_run_id:
            if not args.mlflow_artifact_path:
                raise ValueError(
                    "--mlflow-artifact-path is required with --mlflow-run-id"
                )
            artifact_path = download_mlflow_artifact(
                args.mlflow_run_id, args.mlflow_artifact_path
            )
        elif args.artifact_path:
            artifact_path = args.artifact_path
        else:
            raise ValueError(
                "provide --artifact-path or --mlflow-run-id and "
                "--mlflow-artifact-path"
            )

        if artifact_path.startswith("s3://"):
            artifact_path = download_s3_artifact(artifact_path, os.getcwd())
        digest = artifact_sha256(artifact_path)
        if args.verify_signature and not verify_signature(artifact_path):
            raise ValueError("artifact signature verification failed")

        score = compute_metric(
            args.mode, artifact_path, args.test_data, args.label_col, args.metric
        )
        if not math.isfinite(score):
            raise ValueError("evaluation score must be finite")
        if artifact_sha256(artifact_path) != digest:
            raise ValueError("artifact changed during evaluation")
        result.update({"artifact_path": artifact_path, "artifact_sha256": digest, "score": score})
        passed = (
            score + args.tolerance >= args.baseline
            if args.metric == "accuracy"
            else score <= args.baseline + args.tolerance
        )
        result["status"] = "passed" if passed else "failed"
        return_code = 0 if result["status"] == "passed" else 2
    except Exception as exc:
        logger.exception("Model validation failed")
        result["error"] = str(exc)
        return_code = 1

    output = json.dumps(result, sort_keys=True, allow_nan=False)
    if args.emit_json:
        output_path = Path(args.emit_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(output + "\n", encoding="utf-8")
    print(output)
    return return_code


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    sys.exit(main())
