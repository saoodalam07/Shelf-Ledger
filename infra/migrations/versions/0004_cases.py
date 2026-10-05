"""review cases: owner store, source, outcome, reviewer, and timed evidence clips

Revision ID: 0004
Revises: 0003
Create Date: 2026-10-06

Supports the case service. A review case is opened when units are not billed. A person reviews
it and closes it with one of three outcomes:

- paid_after_check  the customer paid (state Closed)
- false_alarm       nothing was wrong (state Dismissed)
- loss_confirmed    the units are really missing (state Confirmed)

The database refuses impossible case changes: a closed case never changes again, and a case
cannot be decided before someone has started reviewing it. Every evidence clip says which camera
and which time window it covers, and has an expiry (PRV-RET-001).
"""

from alembic import op

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None

STATEMENTS = [
    # ---- cases know their store, how they started and how they ended
    """
    ALTER TABLE case_record
        ADD COLUMN store_id text,
        ADD COLUMN source text,
        ADD COLUMN exit_at timestamptz,
        ADD COLUMN reviewer_id uuid REFERENCES user_account (user_id),
        ADD COLUMN outcome text,
        ADD COLUMN closed_at timestamptz
    """,
    """
    UPDATE case_record c SET
        store_id = (SELECT l.store_id FROM ledger_entry e
                    JOIN shelf_event s ON s.event_id = e.event_id
                    JOIN lane l ON l.lane_id = s.lane_id
                    WHERE e.entry_id = c.entry_id),
        source = 'sweep'
    """,
    """
    ALTER TABLE case_record
        ALTER COLUMN store_id SET NOT NULL,
        ALTER COLUMN source SET NOT NULL,
        ADD CONSTRAINT case_record_source_check CHECK (source IN ('exit', 'sweep')),
        ADD CONSTRAINT case_record_exit_check CHECK ((source = 'exit') = (exit_at IS NOT NULL)),
        ADD CONSTRAINT case_record_review_check CHECK (state <> 'InReview' OR reviewer_id IS NOT NULL),
        ADD CONSTRAINT case_record_outcome_check CHECK (
            (state IN ('Open', 'InReview') AND outcome IS NULL AND closed_at IS NULL)
            OR (state = 'Closed' AND outcome IS NOT DISTINCT FROM 'paid_after_check' AND closed_at IS NOT NULL)
            OR (state = 'Dismissed' AND outcome IS NOT DISTINCT FROM 'false_alarm' AND closed_at IS NOT NULL)
            OR (state = 'Confirmed' AND outcome IS NOT DISTINCT FROM 'loss_confirmed' AND closed_at IS NOT NULL)
        )
    """,
    "CREATE INDEX case_record_store_state_idx ON case_record (store_id, state, created_at)",
    # ---- only these case changes are possible, whoever asks
    """
    CREATE FUNCTION case_record_check_change() RETURNS trigger
    LANGUAGE plpgsql AS $$
    BEGIN
        IF OLD.state IN ('Closed', 'Dismissed', 'Confirmed') THEN
            RAISE EXCEPTION USING ERRCODE = 'restrict_violation',
                MESSAGE = 'a closed case cannot change';
        END IF;
        IF NEW.state = OLD.state THEN
            RETURN NEW;
        END IF;
        IF (OLD.state, NEW.state) IN (
            ('Open', 'InReview'), ('Open', 'Closed'),
            ('InReview', 'Closed'), ('InReview', 'Dismissed'), ('InReview', 'Confirmed')
        ) THEN
            RETURN NEW;
        END IF;
        RAISE EXCEPTION USING ERRCODE = 'check_violation',
            MESSAGE = 'illegal case change ' || OLD.state || ' to ' || NEW.state;
    END;
    $$
    """,
    """
    CREATE TRIGGER case_record_change
        BEFORE UPDATE ON case_record
        FOR EACH ROW EXECUTE FUNCTION case_record_check_change()
    """,
    # ---- evidence clips: which camera, which minutes
    """
    ALTER TABLE evidence
        ADD COLUMN kind text,
        ADD COLUMN lane_id uuid REFERENCES lane (lane_id),
        ADD COLUMN clip_start timestamptz,
        ADD COLUMN clip_end timestamptz
    """,
    """
    UPDATE evidence v SET
        kind = 'pickup',
        lane_id = (SELECT s.lane_id FROM case_record c
                   JOIN ledger_entry e ON e.entry_id = c.entry_id
                   JOIN shelf_event s ON s.event_id = e.event_id
                   WHERE c.case_id = v.case_id),
        clip_start = v.created_at,
        clip_end = v.created_at + interval '1 second'
    """,
    """
    ALTER TABLE evidence
        ALTER COLUMN kind SET NOT NULL,
        ALTER COLUMN clip_start SET NOT NULL,
        ALTER COLUMN clip_end SET NOT NULL,
        ADD CONSTRAINT evidence_kind_check CHECK (kind IN ('pickup', 'exit')),
        ADD CONSTRAINT evidence_lane_check CHECK ((kind = 'pickup') = (lane_id IS NOT NULL)),
        ADD CONSTRAINT evidence_window_check CHECK (clip_end > clip_start),
        ADD CONSTRAINT evidence_expiry_check CHECK (retain_until > created_at)
    """,
]


def upgrade() -> None:
    bind = op.get_bind()
    for statement in STATEMENTS:
        bind.exec_driver_sql(statement)


def downgrade() -> None:
    bind = op.get_bind()
    run = bind.exec_driver_sql
    run("DROP TRIGGER IF EXISTS case_record_change ON case_record")
    run("DROP FUNCTION IF EXISTS case_record_check_change()")
    run(
        "ALTER TABLE evidence "
        "DROP CONSTRAINT evidence_expiry_check, DROP CONSTRAINT evidence_window_check, "
        "DROP CONSTRAINT evidence_lane_check, DROP CONSTRAINT evidence_kind_check, "
        "DROP COLUMN clip_end, DROP COLUMN clip_start, DROP COLUMN lane_id, DROP COLUMN kind"
    )
    run("DROP INDEX IF EXISTS case_record_store_state_idx")
    run(
        "ALTER TABLE case_record "
        "DROP CONSTRAINT case_record_outcome_check, DROP CONSTRAINT case_record_review_check, "
        "DROP CONSTRAINT case_record_exit_check, DROP CONSTRAINT case_record_source_check, "
        "DROP COLUMN closed_at, DROP COLUMN outcome, DROP COLUMN reviewer_id, "
        "DROP COLUMN exit_at, DROP COLUMN source, DROP COLUMN store_id"
    )
