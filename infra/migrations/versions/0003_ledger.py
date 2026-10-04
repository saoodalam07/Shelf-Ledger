"""ledger core: stock movements, stock audit, per-unit entries, entry state rules

Revision ID: 0003
Revises: 0002
Create Date: 2026-10-05

Supports the ledger service (SRS M3).
- stock_movement: the only way stock moves between godown and rack (append-only; a mistake is
  fixed with a new, opposite movement, never an edit).
- stock_audit: the result of every daily audit (append-only).
- ledger_entry: one row per missing unit (was one per event), a new 'Misplaced' state, and a
  database trigger that refuses impossible state changes.
- shelf_event.seq: exact order of events that carry the same timestamp.

Downgrade note: for development databases only. It deletes entries that cannot exist in the
older layout (second and later units of an event) and turns 'Misplaced' entries back to 'Pending'.
"""

from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None

STATEMENTS = [
    # ---- shared guard for tables that may only grow (same idea as audit_log)
    """
    CREATE FUNCTION append_only_block_change() RETURNS trigger
    LANGUAGE plpgsql AS $$
    BEGIN
        RAISE EXCEPTION USING ERRCODE = 'restrict_violation',
            MESSAGE = TG_TABLE_NAME || ' is append-only';
    END;
    $$
    """,
    # ---- stock movements
    """
    CREATE TABLE stock_movement (
        movement_id  uuid PRIMARY KEY DEFAULT gen_random_uuid(),
        store_id     text NOT NULL,
        sku_id       uuid NOT NULL REFERENCES sku (sku_id),
        lane_id      uuid REFERENCES lane (lane_id),
        kind         text NOT NULL CHECK (kind IN (
                         'receive', 'restock', 'pull_back', 'write_off_godown', 'write_off_rack')),
        quantity     integer NOT NULL CHECK (quantity > 0),
        note         text,
        created_by   uuid NOT NULL REFERENCES user_account (user_id),
        occurred_at  timestamptz NOT NULL,
        recorded_at  timestamptz NOT NULL DEFAULT now(),
        -- a movement touches a rack lane exactly when its kind says so
        CHECK ((kind IN ('restock', 'pull_back', 'write_off_rack')) = (lane_id IS NOT NULL)),
        -- a write-off always carries a written reason
        CHECK (kind NOT IN ('write_off_godown', 'write_off_rack')
               OR (note IS NOT NULL AND btrim(note) <> ''))
    )
    """,
    "CREATE INDEX stock_movement_sku_idx ON stock_movement (store_id, sku_id, occurred_at)",
    "CREATE INDEX stock_movement_lane_idx ON stock_movement (lane_id)",
    """
    CREATE TRIGGER stock_movement_no_update_delete
        BEFORE UPDATE OR DELETE ON stock_movement
        FOR EACH ROW EXECUTE FUNCTION append_only_block_change()
    """,
    """
    CREATE TRIGGER stock_movement_no_truncate
        BEFORE TRUNCATE ON stock_movement
        FOR EACH STATEMENT EXECUTE FUNCTION append_only_block_change()
    """,
    # ---- daily audit results
    """
    CREATE TABLE stock_audit (
        audit_id          uuid PRIMARY KEY DEFAULT gen_random_uuid(),
        run_id            uuid NOT NULL,
        store_id          text NOT NULL,
        sku_id            uuid NOT NULL REFERENCES sku (sku_id),
        ran_at            timestamptz NOT NULL,
        godown_stock      integer NOT NULL,
        shelf_expected    integer NOT NULL,
        shelf_observed    integer,
        gap               integer,
        unresolved_units  integer NOT NULL CHECK (unresolved_units >= 0),
        unexplained       integer,
        status            text NOT NULL CHECK (status IN ('ok', 'explained', 'mismatch', 'incomplete')),
        CHECK ((status = 'incomplete') = (shelf_observed IS NULL)),
        CHECK ((shelf_observed IS NULL) = (gap IS NULL)),
        CHECK ((gap IS NULL) = (unexplained IS NULL))
    )
    """,
    "CREATE INDEX stock_audit_run_idx ON stock_audit (run_id)",
    "CREATE INDEX stock_audit_store_time_idx ON stock_audit (store_id, ran_at)",
    """
    CREATE TRIGGER stock_audit_no_update_delete
        BEFORE UPDATE OR DELETE ON stock_audit
        FOR EACH ROW EXECUTE FUNCTION append_only_block_change()
    """,
    """
    CREATE TRIGGER stock_audit_no_truncate
        BEFORE TRUNCATE ON stock_audit
        FOR EACH STATEMENT EXECUTE FUNCTION append_only_block_change()
    """,
    # ---- exact event order
    "ALTER TABLE shelf_event ADD COLUMN seq bigint GENERATED ALWAYS AS IDENTITY",
    # ---- ledger entries: one row per missing unit
    "ALTER TABLE ledger_entry DROP CONSTRAINT ledger_entry_event_id_key",
    "ALTER TABLE ledger_entry DROP CONSTRAINT ledger_entry_state_check",
    """
    ALTER TABLE ledger_entry
        ADD COLUMN unit_no integer NOT NULL DEFAULT 1 CHECK (unit_no > 0),
        ADD COLUMN misplaced_lane_id uuid REFERENCES lane (lane_id),
        ADD COLUMN resolution_ref text,
        ADD COLUMN case_id uuid REFERENCES case_record (case_id),
        ADD CONSTRAINT ledger_entry_event_unit_key UNIQUE (event_id, unit_no),
        ADD CONSTRAINT ledger_entry_state_check
            CHECK (state IN ('Pending', 'Cleared', 'Returned', 'Misplaced', 'OpenCase')),
        -- a finished entry has a finish time, an unfinished one does not
        ADD CONSTRAINT ledger_entry_resolved_check
            CHECK ((state IN ('Cleared', 'Returned')) = (resolved_at IS NOT NULL)),
        ADD CONSTRAINT ledger_entry_misplaced_check
            CHECK (state <> 'Misplaced' OR misplaced_lane_id IS NOT NULL)
    """,
    "CREATE INDEX ledger_entry_pending_idx ON ledger_entry (event_id) WHERE state = 'Pending'",
    "CREATE INDEX entry_candidate_track_idx ON entry_candidate (track_id)",
    # ---- only these state changes are possible, whoever asks
    """
    CREATE FUNCTION ledger_entry_check_transition() RETURNS trigger
    LANGUAGE plpgsql AS $$
    BEGIN
        IF NEW.state = OLD.state THEN
            RETURN NEW;
        END IF;
        IF (OLD.state, NEW.state) IN (
            ('Pending', 'Cleared'), ('Pending', 'Returned'), ('Pending', 'Misplaced'),
            ('Pending', 'OpenCase'), ('Misplaced', 'Returned'),
            ('OpenCase', 'Cleared'), ('OpenCase', 'Returned')
        ) THEN
            RETURN NEW;
        END IF;
        RAISE EXCEPTION USING ERRCODE = 'check_violation',
            MESSAGE = 'illegal ledger_entry change ' || OLD.state || ' to ' || NEW.state;
    END;
    $$
    """,
    """
    CREATE TRIGGER ledger_entry_transition
        BEFORE UPDATE OF state ON ledger_entry
        FOR EACH ROW EXECUTE FUNCTION ledger_entry_check_transition()
    """,
    # ---- grants: movements and audits can be read and added, never changed
    "REVOKE ALL ON stock_movement, stock_audit FROM PUBLIC",
    "GRANT SELECT, INSERT ON stock_movement, stock_audit TO app_user",
]


def upgrade() -> None:
    bind = op.get_bind()
    for statement in STATEMENTS:
        bind.exec_driver_sql(statement)


def downgrade() -> None:
    bind = op.get_bind()
    run = bind.exec_driver_sql
    run("DROP TRIGGER IF EXISTS ledger_entry_transition ON ledger_entry")
    run("DROP FUNCTION IF EXISTS ledger_entry_check_transition()")
    run("DROP TABLE IF EXISTS stock_audit CASCADE")
    run("DROP TABLE IF EXISTS stock_movement CASCADE")
    run("DROP FUNCTION IF EXISTS append_only_block_change()")
    # make the data fit the older layout
    run("UPDATE ledger_entry SET case_id = NULL")
    run(
        "DELETE FROM evidence WHERE case_id IN (SELECT case_id FROM case_record "
        "WHERE entry_id IN (SELECT entry_id FROM ledger_entry WHERE unit_no > 1))"
    )
    run(
        "DELETE FROM case_record WHERE entry_id IN "
        "(SELECT entry_id FROM ledger_entry WHERE unit_no > 1)"
    )
    run("DELETE FROM ledger_entry WHERE unit_no > 1")
    run(
        "UPDATE ledger_entry SET state = 'Pending', misplaced_lane_id = NULL WHERE state = 'Misplaced'"
    )
    run("DROP INDEX IF EXISTS entry_candidate_track_idx")
    run("DROP INDEX IF EXISTS ledger_entry_pending_idx")
    run(
        "ALTER TABLE ledger_entry "
        "DROP CONSTRAINT ledger_entry_misplaced_check, "
        "DROP CONSTRAINT ledger_entry_resolved_check, "
        "DROP CONSTRAINT ledger_entry_state_check, "
        "DROP CONSTRAINT ledger_entry_event_unit_key, "
        "DROP COLUMN case_id, DROP COLUMN resolution_ref, "
        "DROP COLUMN misplaced_lane_id, DROP COLUMN unit_no"
    )
    run(
        "ALTER TABLE ledger_entry ADD CONSTRAINT ledger_entry_state_check "
        "CHECK (state IN ('Pending', 'Cleared', 'Returned', 'OpenCase'))"
    )
    run("ALTER TABLE ledger_entry ADD CONSTRAINT ledger_entry_event_id_key UNIQUE (event_id)")
    run("ALTER TABLE shelf_event DROP COLUMN seq")
