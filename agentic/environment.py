"""Shared deployment environment detection."""
import os


def is_production() -> bool:
    return any(
        os.getenv(name, "").strip().lower() in {"prod", "production"}
        for name in ("AEGIS_ENV", "ENVIRONMENT", "ENV")
    ) or (
        os.getenv("AEGIS_PRODUCTION", "").strip().lower() in {"1", "true", "yes"}
    )
