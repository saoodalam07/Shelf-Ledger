"""Migration 0002 (identity): columns, constraints, grants and a clean step back to 0001."""

import psycopg
import pytest
from alembic import command
from psycopg import errors
from test_migration import EXPECTED_TABLES


def _cols(conn, table):
    rows = conn.execute(
        "SELECT column_name FROM information_schema.columns "
        "WHERE table_schema = 'public' AND table_name = %s",
        (table,),
    ).fetchall()
    return {r[0] for r in rows}


def _user(conn, name):
    return conn.execute(
        "INSERT INTO user_account (username, role, store_id, password_hash) "
        "VALUES (%s, 'cashier', 's1', 'x') RETURNING user_id",
        (name,),
    ).fetchone()[0]


def test_new_columns_exist(owner_conn):
    assert {"failed_attempts", "locked_until"} <= _cols(owner_conn, "user_account")
    assert "public_key" in _cols(owner_conn, "device_registry")


def test_failed_attempts_cannot_be_negative(owner_conn):
    user_id = _user(owner_conn, "neg1")
    with pytest.raises(errors.CheckViolation):
        owner_conn.execute(
            "UPDATE user_account SET failed_attempts = -1 WHERE user_id = %s", (user_id,)
        )


def test_device_public_key_must_be_32_bytes(owner_conn):
    with pytest.raises(errors.CheckViolation):
        owner_conn.execute(
            "INSERT INTO device_registry (device_type, name, public_key) "
            "VALUES ('camera', 'cam-short', %s)",
            (b"too short",),
        )


def test_session_token_hash_is_unique_and_32_bytes(owner_conn):
    user_id = _user(owner_conn, "sess1")
    sql = (
        "INSERT INTO user_session (user_id, token_hash, expires_at) "
        "VALUES (%s, %s, now() + interval '1 hour')"
    )
    owner_conn.execute(sql, (user_id, b"a" * 32))
    with pytest.raises(errors.UniqueViolation):
        owner_conn.execute(sql, (user_id, b"a" * 32))


def test_session_token_hash_wrong_size_rejected(owner_conn):
    user_id = _user(owner_conn, "sess2")
    with pytest.raises(errors.CheckViolation):
        owner_conn.execute(
            "INSERT INTO user_session (user_id, token_hash, expires_at) "
            "VALUES (%s, %s, now() + interval '1 hour')",
            (user_id, b"short"),
        )


def test_session_must_expire_after_creation(owner_conn):
    user_id = _user(owner_conn, "sess3")
    with pytest.raises(errors.CheckViolation):
        owner_conn.execute(
            "INSERT INTO user_session (user_id, token_hash, expires_at) "
            "VALUES (%s, %s, now() - interval '1 hour')",
            (user_id, b"b" * 32),
        )


def test_nonce_is_unique_per_device(owner_conn):
    device_id = owner_conn.execute(
        "INSERT INTO device_registry (device_type, name) VALUES ('camera', 'cam-n1') "
        "RETURNING device_id"
    ).fetchone()[0]
    owner_conn.execute(
        "INSERT INTO event_nonce (device_id, nonce) VALUES (%s, 'n-0000000000000001')",
        (device_id,),
    )
    with pytest.raises(errors.UniqueViolation):
        owner_conn.execute(
            "INSERT INTO event_nonce (device_id, nonce) VALUES (%s, 'n-0000000000000001')",
            (device_id,),
        )


def test_identity_user_can_use_session_and_nonce_tables(identity_conn):
    user_id = _user(identity_conn, "appuse1")
    identity_conn.execute(
        "INSERT INTO user_session (user_id, token_hash, expires_at) "
        "VALUES (%s, %s, now() + interval '1 hour')",
        (user_id, b"c" * 32),
    )
    identity_conn.execute(
        "UPDATE user_session SET revoked_at = now() WHERE user_id = %s", (user_id,)
    )
    identity_conn.execute("DELETE FROM user_session WHERE user_id = %s", (user_id,))
    device_id = identity_conn.execute(
        "INSERT INTO device_registry (device_type, name) VALUES ('camera', 'cam-a1') "
        "RETURNING device_id"
    ).fetchone()[0]
    identity_conn.execute(
        "INSERT INTO event_nonce (device_id, nonce) VALUES (%s, 'n-0000000000000002')",
        (device_id,),
    )
    identity_conn.execute("DELETE FROM event_nonce WHERE device_id = %s", (device_id,))


def test_identity_user_cannot_rewrite_nonce_history(identity_conn):
    with pytest.raises(errors.InsufficientPrivilege):
        identity_conn.execute("UPDATE event_nonce SET nonce = 'x'")


def test_other_roles_have_no_access_to_new_tables(owner_conn):
    for table in ("user_session", "event_nonce"):
        n = owner_conn.execute(
            "SELECT count(*) FROM information_schema.role_table_grants "
            "WHERE table_name = %s AND grantee = 'PUBLIC'",
            (table,),
        ).fetchone()[0]
        assert n == 0


def test_downgrade_to_0001_and_back(alembic_cfg, owner_url):
    command.downgrade(alembic_cfg, "0001")
    with psycopg.connect(owner_url) as conn:
        tables = {
            r[0]
            for r in conn.execute(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema = 'public' AND table_type = 'BASE TABLE'"
            ).fetchall()
        } - {"alembic_version"}
        assert tables == EXPECTED_TABLES - {
            "user_session",
            "event_nonce",
            "stock_movement",
            "stock_audit",
            "cart_track",
            "shelf_alert",
            "track_handoff",
            "user_mfa",
            "mfa_recovery_code",
        }
        assert not {"failed_attempts", "locked_until"} & _cols(conn, "user_account")
        assert "public_key" not in _cols(conn, "device_registry")
    command.upgrade(alembic_cfg, "head")
