"""
Alembic env.py configured to use api.db.Base metadata.

Run migrations with:
  DATABASE_URL=postgresql+psycopg2://postgres:password@localhost:5432/aegis alembic upgrade head
"""
import os
from logging.config import fileConfig

from sqlalchemy import engine_from_config, pool
from alembic import context

# allow finding the api package
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

from api.db import Base
from api import models  # noqa: F401 ensure model modules are imported for metadata
from api.memory import _MemoryBase
from agentic.runtime import AgentBase
from services import model_approvals  # noqa: F401

# this is the Alembic Config object, which provides access to the values within the .ini file
config = context.config

# override sqlalchemy.url from env var if present
db_url = config.attributes.get("database_url") or os.environ.get("DATABASE_URL")
if db_url:
    config.set_main_option("sqlalchemy.url", db_url.replace("%", "%%"))

# Interpret the config file for Python logging.
if config.config_file_name:
    fileConfig(config.config_file_name)

target_metadata = [Base.metadata, AgentBase.metadata, _MemoryBase.metadata]


def run_migrations_offline():
    url = config.get_main_option("sqlalchemy.url")
    context.configure(url=url, target_metadata=target_metadata, literal_binds=True)
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online():
    connectable = engine_from_config(
        config.get_section(config.config_ini_section),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )

    with connectable.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata)
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
