"""two-step sign-in, forced password change, and a separate database role for identity

Revision ID: 0009
Revises: 0008
Create Date: 2026-10-09

Supports Task 12 (SEC-IAM hardening).
- user_mfa: the per-user authenticator secret, stored encrypted (the key lives outside the
  database), with the last accepted time step so a code cannot be used twice.
- mfa_recovery_code: one-use backup codes, stored only as hashes.
- user_account.must_change_password / password_expires_at: set when an admin issues a temporary
  password; the person must choose their own before doing anything else.
- identity_user: a database role that alone may touch passwords, sessions, device keys, nonces
  and two-step secrets. app_user (the business services) loses all of that and keeps only the
  harmless columns of user_account (who someone is), so a flaw in carts, cases, the ledger or
  alerts cannot read or change credentials.

The role itself is created by infra/db/init/01-roles.sh, which must run before this migration.
"""

from alembic import op

revision = "0009"
down_revision = "0008"
branch_labels = None
depends_on = None

# What the business services may still read of user_account: no hash, no counters, no flags.
APP_USER_COLUMNS = "user_id, username, role, store_id, active, created_at"

STATEMENTS = [
    """
    ALTER TABLE user_account
        ADD COLUMN must_change_password boolean NOT NULL DEFAULT false,
        ADD COLUMN password_expires_at timestamptz,
        ADD CONSTRAINT user_account_temp_password_chk
            CHECK (password_expires_at IS NULL OR must_change_password)
    """,
    """
    CREATE TABLE user_mfa (
        user_id        uuid PRIMARY KEY REFERENCES user_account (user_id),
        secret_sealed  bytea NOT NULL CHECK (octet_length(secret_sealed) >= 29),
        confirmed_at   timestamptz,
        last_step      bigint NOT NULL DEFAULT 0 CHECK (last_step >= 0),
        created_at     timestamptz NOT NULL DEFAULT now()
    )
    """,
    """
    CREATE TABLE mfa_recovery_code (
        user_id     uuid NOT NULL REFERENCES user_account (user_id),
        code_hash   bytea NOT NULL CHECK (octet_length(code_hash) = 32),
        created_at  timestamptz NOT NULL DEFAULT now(),
        used_at     timestamptz,
        PRIMARY KEY (user_id, code_hash)
    )
    """,
    "REVOKE ALL ON user_mfa, mfa_recovery_code FROM PUBLIC",
    # ---- identity_user: everything the identity service needs, nothing more
    "GRANT SELECT, INSERT, UPDATE ON user_account, device_registry TO identity_user",
    "GRANT SELECT, INSERT, UPDATE, DELETE ON user_session, user_mfa, mfa_recovery_code "
    "TO identity_user",
    "GRANT SELECT, INSERT, DELETE ON event_nonce TO identity_user",
    "GRANT INSERT ON audit_log TO identity_user",
    # ---- app_user: loses every credential table, keeps only who-someone-is columns
    "REVOKE ALL ON user_account FROM app_user",
    f"GRANT SELECT ({APP_USER_COLUMNS}) ON user_account TO app_user",
    "REVOKE ALL ON user_session, event_nonce, device_registry FROM app_user",
]


def upgrade() -> None:
    bind = op.get_bind()
    exists = bind.exec_driver_sql("SELECT 1 FROM pg_roles WHERE rolname = 'identity_user'")
    if exists.fetchone() is None:
        raise RuntimeError(
            "The database role identity_user does not exist. Run infra/db/init/01-roles.sh "
            "(with IDENTITY_USER_PASSWORD set) before migrating."
        )
    for statement in STATEMENTS:
        bind.exec_driver_sql(statement)


def downgrade() -> None:
    bind = op.get_bind()
    bind.exec_driver_sql("DROP TABLE IF EXISTS mfa_recovery_code CASCADE")
    bind.exec_driver_sql("DROP TABLE IF EXISTS user_mfa CASCADE")
    bind.exec_driver_sql(
        "REVOKE ALL ON user_account, device_registry, user_session, event_nonce, audit_log "
        "FROM identity_user"
    )
    bind.exec_driver_sql("REVOKE ALL ON user_account FROM app_user")
    bind.exec_driver_sql(
        "GRANT SELECT, INSERT, UPDATE ON user_account, device_registry TO app_user"
    )
    bind.exec_driver_sql("GRANT SELECT, INSERT, UPDATE, DELETE ON user_session TO app_user")
    bind.exec_driver_sql("GRANT SELECT, INSERT, DELETE ON event_nonce TO app_user")
    bind.exec_driver_sql(
        "ALTER TABLE user_account DROP CONSTRAINT IF EXISTS user_account_temp_password_chk, "
        "DROP COLUMN IF EXISTS password_expires_at, DROP COLUMN IF EXISTS must_change_password"
    )
