"""Read one bounded inference request from an attached Kubernetes stream."""
from __future__ import annotations

import io
import json
import sys

from agentic.sandbox_runner import main


MAX_REQUEST_BYTES = 16 * 1024 * 1024


def _object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON field")
        result[key] = value
    return result


def _invalid_constant(_value: str) -> None:
    raise ValueError("non-finite JSON number")


def run() -> None:
    request = sys.stdin.buffer.readline(MAX_REQUEST_BYTES + 1)
    if not request.endswith(b"\n") or len(request) > MAX_REQUEST_BYTES:
        raise SystemExit("invalid inference request frame")
    try:
        text = request.decode("utf-8")
        decoded = json.loads(text, object_pairs_hook=_object, parse_constant=_invalid_constant)
    except (UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise SystemExit("invalid inference request JSON") from exc
    if (
        not isinstance(decoded, dict) or set(decoded) != {"payload", "environment"}
        or decoded["environment"] != {}
        or not isinstance(decoded["payload"], dict)
        or set(decoded["payload"]) != {"model", "features"}
    ):
        raise SystemExit("invalid inference request contents")
    main("services.model_sandbox_runner:predict", io.StringIO(text))


if __name__ == "__main__":
    run()
