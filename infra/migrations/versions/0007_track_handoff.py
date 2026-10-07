"""track handoff: the tracker lost a person and picked them up again (SRS M1)

Revision ID: 0007
Revises: 0006
Create Date: 2026-10-07

Cameras sometimes lose a person and start a fresh anonymous track a few seconds later. Units
taken on the old track would then never reach the exit. A handoff says "this new track is the
same visit as that old one". It holds two random track IDs and a time, nothing else: no name, no
face, no link across visits.

The database keeps these promises, whoever asks:
- a track continues into at most one other track, and a track continues at most one other
  (so a chain never branches);
- both tracks are in the same store, and the new one is not older than the old one;
- a person who already left through the exit does not continue into a new track;
- a chain never loops back on itself;
- a handoff is never changed or deleted (only a purged track takes its handoff with it).
"""

from alembic import op

revision = "0007"
down_revision = "0006"
branch_labels = None
depends_on = None

STATEMENTS = [
    """
    CREATE TABLE track_handoff (
        old_track_id  uuid PRIMARY KEY REFERENCES person_track (track_id) ON DELETE CASCADE,
        new_track_id  uuid NOT NULL UNIQUE REFERENCES person_track (track_id) ON DELETE CASCADE,
        linked_at     timestamptz NOT NULL,
        CHECK (old_track_id <> new_track_id)
    )
    """,
    """
    CREATE FUNCTION track_handoff_guard() RETURNS trigger
    LANGUAGE plpgsql AS $$
    DECLARE
        old_row record;
        new_row record;
    BEGIN
        IF TG_OP = 'DELETE' AND (
            SELECT count(*) FROM person_track
             WHERE track_id IN (OLD.old_track_id, OLD.new_track_id)
        ) < 2 THEN
            RETURN OLD;  -- a track purged for privacy takes its handoff with it
        END IF;
        IF TG_OP <> 'INSERT' THEN
            RAISE EXCEPTION USING ERRCODE = 'restrict_violation',
                MESSAGE = 'a track handoff cannot be changed or deleted';
        END IF;
        -- two workers linking tracks of the same chain at once must see each other
        PERFORM pg_advisory_xact_lock(hashtextextended('handoff:' || NEW.old_track_id::text, 0));
        PERFORM pg_advisory_xact_lock(hashtextextended('handoff:' || NEW.new_track_id::text, 0));
        SELECT * INTO old_row FROM person_track WHERE track_id = NEW.old_track_id;
        SELECT * INTO new_row FROM person_track WHERE track_id = NEW.new_track_id;
        IF old_row.store_id <> new_row.store_id THEN
            RAISE EXCEPTION USING ERRCODE = 'check_violation',
                MESSAGE = 'a handoff stays inside one store';
        END IF;
        IF new_row.first_seen < old_row.first_seen THEN
            RAISE EXCEPTION USING ERRCODE = 'check_violation',
                MESSAGE = 'a handoff cannot go back in time';
        END IF;
        IF EXISTS (SELECT 1 FROM line_crossing
                    WHERE track_id = NEW.old_track_id AND line = 'exit'
                      AND direction = 'outbound') THEN
            RAISE EXCEPTION USING ERRCODE = 'check_violation',
                MESSAGE = 'a person who left the shop does not continue';
        END IF;
        IF EXISTS (
            WITH RECURSIVE chain(track_id) AS (
                SELECT NEW.old_track_id
                UNION
                SELECT h.old_track_id FROM track_handoff h JOIN chain c
                    ON h.new_track_id = c.track_id
            )
            SELECT 1 FROM chain WHERE track_id = NEW.new_track_id
        ) THEN
            RAISE EXCEPTION USING ERRCODE = 'check_violation',
                MESSAGE = 'a handoff chain cannot loop';
        END IF;
        RETURN NEW;
    END;
    $$
    """,
    """
    CREATE TRIGGER track_handoff_guard_trg
        BEFORE INSERT OR UPDATE OR DELETE ON track_handoff
        FOR EACH ROW EXECUTE FUNCTION track_handoff_guard()
    """,
    # append only: the app can add and read handoffs, never change or remove them
    "GRANT SELECT, INSERT ON track_handoff TO app_user",
]


def upgrade() -> None:
    bind = op.get_bind()
    for statement in STATEMENTS:
        bind.exec_driver_sql(statement)


def downgrade() -> None:
    bind = op.get_bind()
    run = bind.exec_driver_sql
    run("DROP TRIGGER IF EXISTS track_handoff_guard_trg ON track_handoff")
    run("DROP FUNCTION IF EXISTS track_handoff_guard()")
    run("DROP TABLE IF EXISTS track_handoff")
