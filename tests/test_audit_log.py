"""audit_log is append-only: INSERT and SELECT only, for every role."""

import psycopg
import pytest
from psycopg import errors


def _insert(conn):
    conn.execute(
        "INSERT INTO audit_log (action, object, ip) VALUES ('login', 'user:test', '10.0.0.1')"
    )


def test_app_user_can_insert_and_select(app_conn):
    _insert(app_conn)
    n = app_conn.execute("SELECT count(*) FROM audit_log").fetchone()[0]
    assert n >= 1


def test_app_user_cannot_update(app_conn):
    _insert(app_conn)
    with pytest.raises(errors.InsufficientPrivilege):
        app_conn.execute("UPDATE audit_log SET action = 'tampered'")


def test_app_user_cannot_delete(app_conn):
    _insert(app_conn)
    with pytest.raises(errors.InsufficientPrivilege):
        app_conn.execute("DELETE FROM audit_log")


def test_app_user_cannot_truncate(app_conn):
    with pytest.raises(errors.InsufficientPrivilege):
        app_conn.execute("TRUNCATE audit_log")


# Defence in depth: even the table owner is stopped by the trigger.


def test_trigger_blocks_update_for_owner(owner_conn):
    _insert(owner_conn)
    with pytest.raises(errors.RestrictViolation, match="append-only"):
        owner_conn.execute("UPDATE audit_log SET action = 'tampered'")


def test_trigger_blocks_delete_for_owner(owner_conn):
    _insert(owner_conn)
    with pytest.raises(errors.RestrictViolation, match="append-only"):
        owner_conn.execute("DELETE FROM audit_log")


def test_trigger_blocks_truncate_for_owner(owner_conn):
    with pytest.raises(errors.RestrictViolation, match="append-only"):
        owner_conn.execute("TRUNCATE audit_log")


def test_log_id_cannot_be_forged(app_conn):
    with pytest.raises(psycopg.Error):
        app_conn.execute(
            "INSERT INTO audit_log (log_id, action, object) VALUES (1, 'login', 'user:test')"
        )
