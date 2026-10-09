"""devices belong to one store (SEC-DEV)

Revision ID: 0008
Revises: 0007
Create Date: 2026-10-09

A camera or edge server signs its events with its own key, but until now nothing said which store
it belongs to, so a device of one store could in principle write into another. A device now has a
store. The API accepts an event only for lanes, tracks and trolleys of that store, and refuses a
device that has no store at all.

Once a device has a store it never changes: a device that moves is revoked and registered again.
"""

from alembic import op

revision = "0008"
down_revision = "0007"
branch_labels = None
depends_on = None

STATEMENTS = [
    """
    ALTER TABLE device_registry
        ADD COLUMN store_id text
            CHECK (store_id IS NULL OR store_id ~ '^[A-Za-z0-9][A-Za-z0-9._-]{0,31}$')
    """,
    """
    CREATE FUNCTION device_store_guard() RETURNS trigger
    LANGUAGE plpgsql AS $$
    BEGIN
        IF OLD.store_id IS NOT NULL AND NEW.store_id IS DISTINCT FROM OLD.store_id THEN
            RAISE EXCEPTION USING ERRCODE = 'restrict_violation',
                MESSAGE = 'the store of a device cannot change';
        END IF;
        RETURN NEW;
    END;
    $$
    """,
    """
    CREATE TRIGGER device_store_guard_trg
        BEFORE UPDATE ON device_registry
        FOR EACH ROW EXECUTE FUNCTION device_store_guard()
    """,
]


def upgrade() -> None:
    bind = op.get_bind()
    for statement in STATEMENTS:
        bind.exec_driver_sql(statement)


def downgrade() -> None:
    bind = op.get_bind()
    run = bind.exec_driver_sql
    run("DROP TRIGGER IF EXISTS device_store_guard_trg ON device_registry")
    run("DROP FUNCTION IF EXISTS device_store_guard()")
    run("ALTER TABLE device_registry DROP COLUMN IF EXISTS store_id")
