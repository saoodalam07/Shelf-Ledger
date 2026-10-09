"""Migration 0009: the identity role owns credentials, and the business role cannot see them."""

import psycopg
import pytest
from alembic import command
from psycopg import errors

IDENTITY_TABLES = [
    "user_session",
    "event_nonce",
    "device_registry",
    "user_mfa",
    "mfa_recovery_code",
]
SAFE_COLUMNS = "user_id, username, role, store_id, active, created_at"


def _tables(conn):
    return {
        r[0]
        for r in conn.execute(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema = 'public' AND table_type = 'BASE TABLE'"
        ).fetchall()
    } - {"alembic_version"}


# ------------------------------------------------------------------ the business role


def test_app_user_can_still_read_who_someone_is(app_conn):
    app_conn.execute(f"SELECT {SAFE_COLUMNS} FROM user_account LIMIT 1")


@pytest.mark.parametrize(
    "column",
    [
        "password_hash",
        "failed_attempts",
        "locked_until",
        "mfa_enabled",
        "must_change_password",
        "password_expires_at",
    ],
)
def test_app_user_cannot_read_any_credential_column(app_conn, column):
    with pytest.raises(errors.InsufficientPrivilege):
        app_conn.execute(f"SELECT {column} FROM user_account")


def test_app_user_cannot_select_star_from_users(app_conn):
    with pytest.raises(errors.InsufficientPrivilege):
        app_conn.execute("SELECT * FROM user_account")


def test_app_user_cannot_write_users(app_conn):
    with pytest.raises(errors.InsufficientPrivilege):
        app_conn.execute(
            "INSERT INTO user_account (username, role, store_id, password_hash) "
            "VALUES ('sneaky', 'admin', 's1', 'x')"
        )
    app_conn.rollback()
    with pytest.raises(errors.InsufficientPrivilege):
        app_conn.execute("UPDATE user_account SET role = 'admin'")
    app_conn.rollback()
    with pytest.raises(errors.InsufficientPrivilege):
        app_conn.execute("UPDATE user_account SET active = true")


@pytest.mark.parametrize("table", IDENTITY_TABLES)
def test_app_user_has_nothing_to_do_with_the_identity_tables(app_conn, table):
    with pytest.raises(errors.InsufficientPrivilege):
        app_conn.execute(f"SELECT 1 FROM {table}")
    app_conn.rollback()
    with pytest.raises(errors.InsufficientPrivilege):
        app_conn.execute(f"DELETE FROM {table}")


def test_foreign_keys_to_users_still_work_for_the_business_role(app_conn, make_user):
    # a cart records who opened it: the row refers to user_account although app_user cannot
    # read the credential columns, and a made-up person is still refused
    user = make_user("cashier")
    app_conn.execute(
        "INSERT INTO trolley_cart (trolley_no, store_id, opened_by) VALUES (900001, 's', %s)",
        (user.user_id,),
    )
    app_conn.rollback()
    with pytest.raises(errors.ForeignKeyViolation):
        app_conn.execute(
            "INSERT INTO trolley_cart (trolley_no, store_id, opened_by) "
            "VALUES (900002, 's', gen_random_uuid())"
        )


# ----------------------------------------------------------------- the identity role


def test_identity_user_can_do_its_job(identity_conn):
    uid = identity_conn.execute(
        "INSERT INTO user_account (username, role, store_id, password_hash) "
        "VALUES ('idprobe1', 'cashier', 's1', 'x') RETURNING user_id"
    ).fetchone()[0]
    identity_conn.execute(
        "UPDATE user_account SET failed_attempts = 1, must_change_password = true, "
        "password_expires_at = now() WHERE user_id = %s",
        (uid,),
    )
    identity_conn.execute(
        "INSERT INTO user_mfa (user_id, secret_sealed) VALUES (%s, %s)", (uid, b"x" * 40)
    )
    identity_conn.execute(
        "INSERT INTO mfa_recovery_code (user_id, code_hash) VALUES (%s, %s)", (uid, b"h" * 32)
    )
    identity_conn.execute("DELETE FROM mfa_recovery_code WHERE user_id = %s", (uid,))
    identity_conn.execute("DELETE FROM user_mfa WHERE user_id = %s", (uid,))
    identity_conn.execute(
        "INSERT INTO audit_log (action, object) VALUES ('probe', 'identity_user')"
    )


def test_identity_user_cannot_delete_users(identity_conn):
    with pytest.raises(errors.InsufficientPrivilege):
        identity_conn.execute("DELETE FROM user_account")


def test_identity_user_cannot_touch_business_tables(identity_conn, owner_url):
    with psycopg.connect(owner_url) as owner:
        others = sorted(_tables(owner) - set(IDENTITY_TABLES) - {"user_account", "audit_log"})
    assert "sku" in others and "ledger_entry" in others and "case_record" in others
    for table in others:
        with pytest.raises(errors.InsufficientPrivilege):
            identity_conn.execute(f"SELECT 1 FROM {table}")
        identity_conn.rollback()
        with pytest.raises(errors.InsufficientPrivilege):
            identity_conn.execute(f"DELETE FROM {table}")
        identity_conn.rollback()


def test_identity_user_can_only_add_to_the_audit_log(identity_conn):
    with pytest.raises(errors.InsufficientPrivilege):
        identity_conn.execute("SELECT 1 FROM audit_log")
    identity_conn.rollback()
    with pytest.raises(errors.InsufficientPrivilege):
        identity_conn.execute("UPDATE audit_log SET reason = 'x'")
    identity_conn.rollback()
    with pytest.raises(errors.InsufficientPrivilege):
        identity_conn.execute("DELETE FROM audit_log")


def test_identity_user_has_no_schema_rights(identity_conn):
    with pytest.raises(errors.InsufficientPrivilege):
        identity_conn.execute("CREATE TABLE sneaky (id int)")
    identity_conn.rollback()
    with pytest.raises(errors.InsufficientPrivilege):
        identity_conn.execute("SELECT * FROM alembic_version")
    identity_conn.rollback()
    row = identity_conn.execute(
        "SELECT rolsuper, rolcreaterole, rolcreatedb FROM pg_roles WHERE rolname = current_user"
    ).fetchone()
    assert row == (False, False, False)


def test_the_three_roles_are_three_different_logins(owner_conn):
    names = {
        r[0]
        for r in owner_conn.execute(
            "SELECT rolname FROM pg_roles WHERE rolname IN "
            "('migration_owner', 'app_user', 'identity_user') AND rolcanlogin"
        ).fetchall()
    }
    assert names == {"migration_owner", "app_user", "identity_user"}


# --------------------------------------------------------------------- the new columns


def test_a_password_expiry_only_makes_sense_with_a_forced_change(owner_conn):
    with pytest.raises(errors.CheckViolation):
        owner_conn.execute(
            "INSERT INTO user_account (username, role, store_id, password_hash, "
            "password_expires_at) VALUES ('expiry1', 'cashier', 's1', 'x', now())"
        )


def test_a_sealed_secret_has_a_minimum_size(owner_conn):
    uid = owner_conn.execute(
        "INSERT INTO user_account (username, role, store_id, password_hash) "
        "VALUES ('sealed1', 'cashier', 's1', 'x') RETURNING user_id"
    ).fetchone()[0]
    with pytest.raises(errors.CheckViolation):
        owner_conn.execute(
            "INSERT INTO user_mfa (user_id, secret_sealed) VALUES (%s, %s)", (uid, b"short")
        )


def test_recovery_code_hashes_must_be_32_bytes(owner_conn):
    uid = owner_conn.execute(
        "INSERT INTO user_account (username, role, store_id, password_hash) "
        "VALUES ('recov1', 'cashier', 's1', 'x') RETURNING user_id"
    ).fetchone()[0]
    with pytest.raises(errors.CheckViolation):
        owner_conn.execute(
            "INSERT INTO mfa_recovery_code (user_id, code_hash) VALUES (%s, %s)", (uid, b"x")
        )


def test_nothing_is_open_to_public(owner_conn):
    for table in ["user_mfa", "mfa_recovery_code"]:
        n = owner_conn.execute(
            "SELECT count(*) FROM information_schema.role_table_grants "
            "WHERE table_name = %s AND grantee = 'PUBLIC'",
            (table,),
        ).fetchone()[0]
        assert n == 0


# ------------------------------------------------------------------ stepping back and forth


def test_downgrade_to_0008_gives_the_old_grants_back_and_upgrade_removes_them(
    alembic_cfg, owner_url, app_url
):
    command.downgrade(alembic_cfg, "0008")
    try:
        with psycopg.connect(owner_url) as owner:
            assert {"user_mfa", "mfa_recovery_code"}.isdisjoint(_tables(owner))
        with psycopg.connect(app_url) as app:
            app.execute("SELECT password_hash FROM user_account LIMIT 1")  # the old, wide grant
    finally:
        command.upgrade(alembic_cfg, "head")
    with psycopg.connect(app_url) as app:
        with pytest.raises(errors.InsufficientPrivilege):
            app.execute("SELECT password_hash FROM user_account LIMIT 1")
