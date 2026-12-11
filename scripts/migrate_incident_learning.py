#!/usr/bin/env python
"""Provision the incident-learning tables in the explicitly configured AI database."""
from __future__ import annotations

import os
import sys

from sqlalchemy import create_engine

from agentic.deployment import require_postgresql
from agentic.environment import is_production
from services.incident_learning import IncidentLearningBase


def main() -> int:
    url = os.getenv("AEGIS_AI_DATABASE_URL")
    if not url:
        print("AEGIS_AI_DATABASE_URL must be set", file=sys.stderr)
        return 1
    if is_production():
        require_postgresql(url, "AI database")
    engine = create_engine(url)
    try:
        with engine.begin() as connection:
            IncidentLearningBase.metadata.create_all(connection)
    finally:
        engine.dispose()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
