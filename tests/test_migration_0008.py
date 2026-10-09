"""Migration 0008: a device belongs to one store, and that never changes."""

import uuid

import psycopg
import pytest
from alembic import command
from psycopg import errors

KEY = b"k" * 32


def _device(conn, store=None, name=None):
    return conn.execute(
        "INSERT INTO device_registry (device_type, name, public_key, store_id) "
        "VALUES ('camera', %s, %s, %s) RETURNING device_id",
        (name or f"cam-{uuid.uuid4().hex[:8]}", KEY, store),
    ).fetchone()[0]


def test_a_device_may_have_a_store_or_none(owner_conn):
    assert _device(owner_conn, "shop-1")
    assert _device(owner_conn, None)


@pytest.mark.parametrize("store", ["", " x", "-x", "a b", "x" * 33, "a;b", "a'b"])
def test_a_badly_formed_store_is_refused(owner_conn, store):
    with pytest.raises(errors.CheckViolation), owner_conn.transaction():
        _device(owner_conn, store)


def test_the_store_of_a_device_cannot_change(owner_conn):
    device = _device(owner_conn, "shop-1")
    with pytest.raises(errors.RestrictViolation), owner_conn.transaction():
        owner_conn.execute(
            "UPDATE device_registry SET store_id = 'shop-2' WHERE device_id = %s", (device,)
        )
    with pytest.raises(errors.RestrictViolation), owner_conn.transaction():
        owner_conn.execute(
            "UPDATE device_registry SET store_id = NULL WHERE device_id = %s", (device,)
        )
    assert owner_conn.execute(
        "SELECT store_id FROM device_registry WHERE device_id = %s", (device,)
    ).fetchone() == ("shop-1",)


def test_other_columns_of_a_device_can_still_change(owner_conn):
    device = _device(owner_conn, "shop-1")
    owner_conn.execute(
        "UPDATE device_registry SET status = 'revoked' WHERE device_id = %s", (device,)
    )


def test_an_old_device_without_a_store_may_get_one_once(owner_conn):
    device = _device(owner_conn, None)
    owner_conn.execute(
        "UPDATE device_registry SET store_id = 'shop-1' WHERE device_id = %s", (device,)
    )
    with pytest.raises(errors.RestrictViolation), owner_conn.transaction():
        owner_conn.execute(
            "UPDATE device_registry SET store_id = 'shop-2' WHERE device_id = %s", (device,)
        )


def test_the_app_role_cannot_drop_the_guard(app_conn):
    with pytest.raises(errors.InsufficientPrivilege), app_conn.transaction():
        app_conn.execute("DROP TRIGGER device_store_guard_trg ON device_registry")


def test_downgrade_to_0007_and_back(alembic_cfg, owner_url):
    command.downgrade(alembic_cfg, "0007")
    with psycopg.connect(owner_url) as conn:
        columns = conn.execute(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_name = 'device_registry'"
        ).fetchall()
        assert ("store_id",) not in columns
        assert conn.execute(
            "SELECT count(*) FROM pg_proc WHERE proname = 'device_store_guard'"
        ).fetchone() == (0,)
    command.upgrade(alembic_cfg, "head")
    with psycopg.connect(owner_url) as conn:
        assert ("store_id",) in conn.execute(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_name = 'device_registry'"
        ).fetchall()
