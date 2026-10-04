"""identity: account lockout, login sessions, device keys, event nonces

Revision ID: 0002
Revises: 0001
Create Date: 2026-10-04

Supports the identity service (SRS section 11, SEC-IAM, SEC-DEV).
- user_account: failed-attempt counter and lock time for brute-force protection.
- device_registry: the device's Ed25519 public key (the private key never leaves the device).
- user_session: login sessions. Only a SHA-256 hash of the token is stored, never the token.
- event_nonce: remembers nonces already seen so a captured signed event cannot be replayed.
"""

from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None

STATEMENTS = [
    """
    ALTER TABLE user_account
        ADD COLUMN failed_attempts integer NOT NULL DEFAULT 0 CHECK (failed_attempts >= 0),
        ADD COLUMN locked_until timestamptz
    """,
    """
    ALTER TABLE device_registry
        ADD COLUMN public_key bytea
            CHECK (public_key IS NULL OR octet_length(public_key) = 32)
    """,
    """
    CREATE TABLE user_session (
        session_id    uuid PRIMARY KEY DEFAULT gen_random_uuid(),
        user_id       uuid NOT NULL REFERENCES user_account (user_id),
        token_hash    bytea NOT NULL UNIQUE CHECK (octet_length(token_hash) = 32),
        created_at    timestamptz NOT NULL DEFAULT now(),
        last_seen_at  timestamptz NOT NULL DEFAULT now(),
        expires_at    timestamptz NOT NULL,
        revoked_at    timestamptz,
        CHECK (expires_at > created_at)
    )
    """,
    "CREATE INDEX user_session_user_idx ON user_session (user_id)",
    """
    CREATE TABLE event_nonce (
        device_id  uuid NOT NULL REFERENCES device_registry (device_id),
        nonce      text NOT NULL,
        seen_at    timestamptz NOT NULL DEFAULT now(),
        PRIMARY KEY (device_id, nonce)
    )
    """,
    "CREATE INDEX event_nonce_seen_idx ON event_nonce (seen_at)",
    "REVOKE ALL ON user_session, event_nonce FROM PUBLIC",
    "GRANT SELECT, INSERT, UPDATE, DELETE ON user_session TO app_user",
    "GRANT SELECT, INSERT, DELETE ON event_nonce TO app_user",
]


def upgrade() -> None:
    bind = op.get_bind()
    for statement in STATEMENTS:
        bind.exec_driver_sql(statement)


def downgrade() -> None:
    bind = op.get_bind()
    bind.exec_driver_sql("DROP TABLE IF EXISTS event_nonce CASCADE")
    bind.exec_driver_sql("DROP TABLE IF EXISTS user_session CASCADE")
    bind.exec_driver_sql("ALTER TABLE device_registry DROP COLUMN IF EXISTS public_key")
    bind.exec_driver_sql(
        "ALTER TABLE user_account "
        "DROP COLUMN IF EXISTS locked_until, DROP COLUMN IF EXISTS failed_attempts"
    )
