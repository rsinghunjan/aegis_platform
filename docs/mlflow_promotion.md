# Legacy MLflow registry

**Not a production promotion path.** The signed promotion workflow is blocked.
The legacy governance `/promote` endpoint always returns 503; its production
promotion and serving-reference helpers are disabled. The legacy MLflow
registration helper also fails before downloading or signing an artifact when
production is selected through `AEGIS_ENV`, `ENVIRONMENT`, `ENV`, or
`AEGIS_PRODUCTION`.

In development only, `scripts/promote_mlflow_run.py` can download an MLflow
artifact and register it in the local `AEGIS_MODEL_REGISTRY_DIR`. The optional
`--sign-key` uses the existing local signing mechanism; it is not the AWS KMS
attestation or a deployment approval. The optional validation-result digest
only checks that the downloaded artifact matches the supplied result; it does
not establish trusted evaluation. Treat generated artifacts and metadata as
local demonstrations, not as permission to serve a model.

Do not configure the older unsigned workflow or legacy registries as production
release gates. A production workflow still requires isolated evaluation,
trusted signing, artifact-specific approval, verified deployment and rollback.
See [production model release controls](production-agent-platform.md#planned-model-release-controls).
