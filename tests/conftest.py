"""Shared fixtures. Tests need a running Postgres with the roles from 01-roles.sh.

Required environment (see .env.example):
    MIGRATION_DATABASE_URL  connects as migration_owner
    APP_DATABASE_URL        connects as app_user
"""

import os
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import psycopg
import pytest
from alembic import command
from alembic.config import Config

from shelfledger.identity import IdentityService, connect_with
from shelfledger.identity.passwords import hash_password
from shelfledger.ledger import LedgerService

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


# ------------------------------------------------------------- identity helpers
# Identity tests commit real rows (a failed login must stay in the audit log even though the
# call raised an error), and audit_log can never be cleaned. So every test uses its own
# random store and usernames instead of relying on an empty database.


class FakeClock:
    """A clock the test can move forward."""

    def __init__(self) -> None:
        self.now = datetime(2026, 10, 5, 12, 0, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, **kwargs) -> None:
        self.now += timedelta(**kwargs)


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def service(migrated, app_url, clock) -> IdentityService:
    return IdentityService(connect_with(app_url), clock=clock)


@pytest.fixture
def store() -> str:
    return f"t-{uuid.uuid4().hex[:10]}"


GOOD_PASSWORD = "correct horse battery staple"


@pytest.fixture
def make_user(migrated, owner_url, store):
    """Insert a user directly (as the migration owner) and return its details."""

    def _make(role="cashier", *, password=GOOD_PASSWORD, store_id=None, active=True, name=None):
        username = name or f"u{uuid.uuid4().hex[:10]}"
        store_value = store_id or store
        with psycopg.connect(owner_url) as conn:
            user_id = conn.execute(
                "INSERT INTO user_account (username, role, store_id, password_hash, active) "
                "VALUES (%s, %s, %s, %s, %s) RETURNING user_id",
                (username, role, store_value, hash_password(password), active),
            ).fetchone()[0]
        return SimpleNamespace(
            user_id=user_id, username=username, password=password, store=store_value, role=role
        )

    return _make


@pytest.fixture
def login(service):
    def _login(user):
        return service.login(user.username, user.password)

    return _login


@pytest.fixture
def audit_rows(owner_url):
    """Committed audit rows as (action, object, reason, user_id), oldest first."""

    def _rows(*, user_id=None, action=None, object_like=None):
        clauses, params = [], []
        if user_id is not None:
            clauses.append("user_id = %s")
            params.append(user_id)
        if action is not None:
            clauses.append("action = %s")
            params.append(action)
        if object_like is not None:
            clauses.append("object LIKE %s")
            params.append(object_like)
        where = " AND ".join(clauses) or "true"
        with psycopg.connect(owner_url) as conn:
            return conn.execute(
                f"SELECT action, object, reason, user_id FROM audit_log WHERE {where} "
                "ORDER BY log_id",
                params,
            ).fetchall()

    return _rows


@pytest.fixture
def db_value(owner_url):
    """Read one committed value, e.g. db_value('SELECT active FROM user_account WHERE ...', id)."""

    def _value(sql, *params):
        with psycopg.connect(owner_url) as conn:
            row = conn.execute(sql, params).fetchone()
        return None if row is None else row[0]

    return _value


# --------------------------------------------------------------- ledger helpers


@pytest.fixture
def ledger(migrated, app_url, service, clock) -> LedgerService:
    return LedgerService(connect_with(app_url), service, clock=clock)


@pytest.fixture
def make_sku(migrated, owner_url):
    def _make(name="Lays Masala 30g", price=30):
        barcode = f"89{uuid.uuid4().int % 10**11:011d}"
        with psycopg.connect(owner_url) as conn:
            sku_id = conn.execute(
                "INSERT INTO sku (barcode, name, price) VALUES (%s, %s, %s) RETURNING sku_id",
                (barcode, name, price),
            ).fetchone()[0]
        return SimpleNamespace(sku_id=sku_id, name=name, barcode=barcode, price=price)

    return _make


@pytest.fixture
def make_lane(migrated, owner_url, store):
    def _make(sku, opening=0, store_id=None):
        with psycopg.connect(owner_url) as conn:
            return conn.execute(
                "INSERT INTO lane (store_id, rack_id, sku_id, opening_stock) "
                "VALUES (%s, %s, %s, %s) RETURNING lane_id",
                (store_id or store, f"R{uuid.uuid4().hex[:4]}", sku.sku_id, opening),
            ).fetchone()[0]

    return _make


@pytest.fixture
def make_track(ledger, clock, store):
    def _make(store_id=None):
        return ledger.open_track(store_id or store, clock.now)

    return _make


@pytest.fixture
def entry_state(owner_url):
    """Current state of one ledger entry."""

    def _state(entry_id):
        with psycopg.connect(owner_url) as conn:
            return conn.execute(
                "SELECT state FROM ledger_entry WHERE entry_id = %s", (entry_id,)
            ).fetchone()[0]

    return _state
