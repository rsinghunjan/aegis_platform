"""Untrusted model inference entrypoint; run only inside the evaluator sandbox."""
from __future__ import annotations

import base64
import io


def predict(payload: dict) -> dict:
    import joblib

    model = joblib.load(io.BytesIO(base64.b64decode(payload["model"], validate=True)))
    predictions = model.predict(payload["features"])
    if hasattr(predictions, "tolist"):
        predictions = predictions.tolist()
    return {"predictions": predictions}
