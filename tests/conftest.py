"""Shared fixtures. Tests need a running Postgres with the roles from 01-roles.sh.

Required environment (see .env.example):
    MIGRATION_DATABASE_URL  connects as migration_owner
    APP_DATABASE_URL        connects as app_user
"""

import os
from pathlib import Path

import psycopg
import pytest
from alembic import command
from alembic.config import Config

ROOT = Path(__file__).resolve().parents[1]


def _env_url(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        pytest.fail(f"{name} is not set. Copy .env.example to .env and load it first.")
    # SQLAlchemy URLs carry a driver suffix that plain psycopg does not understand
    return value.replace("postgresql+psycopg://", "postgresql://")


@pytest.fixture(scope="session")
def alembic_cfg() -> Config:
    cfg = Config(str(ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(ROOT / "infra" / "migrations"))
    return cfg


@pytest.fixture(scope="session")
def owner_url() -> str:
    return _env_url("MIGRATION_DATABASE_URL")


@pytest.fixture(scope="session")
def app_url() -> str:
    return _env_url("APP_DATABASE_URL")


@pytest.fixture(scope="session")
def migrated(alembic_cfg: Config) -> None:
    """Start from an empty schema and apply every migration."""
    command.downgrade(alembic_cfg, "base")
    command.upgrade(alembic_cfg, "head")


def _connect(url: str):
    conn = psycopg.connect(url)
    try:
        yield conn
    finally:
        conn.rollback()  # tests never leave data behind
        conn.close()


@pytest.fixture
def owner_conn(migrated, owner_url):
    yield from _connect(owner_url)


@pytest.fixture
def app_conn(migrated, app_url):
    yield from _connect(app_url)
