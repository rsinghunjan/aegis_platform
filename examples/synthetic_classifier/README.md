# Synthetic classifier reference

This local-only example trains a binary classifier on invented numeric data and
evaluates it on a separate, versioned dataset. The labels are determined by
whether `feature_a + feature_b` is positive. Both datasets are deliberately
small and linearly separable; they do not represent a real application.

The reference criterion is **accuracy >= 0.90** on `evaluation.csv`. It is an
example check, not an approved production policy or evidence for deployment.
Do not use the reference model, dataset, or threshold to approve a production
model. Production requires reviewed, representative datasets and thresholds
specific to the model and its use.

The evaluator supports `accuracy` (higher is better) and `rmse` (lower is
better). Torch evaluation is disabled until a real labeled evaluation is
implemented. These local results are not trusted production attestations.

From the repository root, with Python and pip:

```bash
python -m pip install scikit-learn==1.7.2 pandas==2.3.3
workdir=$(mktemp -d)
python examples/synthetic_classifier/train.py --output "$workdir/model.joblib"
python scripts/evaluate_model.py \
  --artifact-path "$workdir/model.joblib" \
  --mode sklearn --metric accuracy --baseline 0.90 \
  --test-data examples/synthetic_classifier/evaluation.csv \
  --emit-json "$workdir/evaluation.json"
```

The training script refuses to overwrite an existing artifact. The evaluation
result includes the artifact's SHA-256 so the evaluated bytes can be compared
with a promotion candidate. `joblib` deserialization can execute code: run
this example only with artifacts you trust, in an isolated environment.
