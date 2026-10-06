"""shelf alerts: a product found on the wrong rack (SRS M2)

Revision ID: 0006
Revises: 0005
Create Date: 2026-10-07

One row per product left on a rack that holds something else. It tells floor staff what to move
and where. It never holds a person: no track, no name, no clip.

    Open -> Fixed       staff moved it back (or the camera saw it gone)
    Open -> Escalated   staff could not find it, or nobody dealt with it in time
    Escalated -> Fixed  it turned up and was moved back
    Open / Escalated -> Closed   a manager closed it with a written reason

The database keeps these promises, whoever asks:
- only one live alert per product and rack, so the camera seeing the same item again updates
  the alert instead of adding another;
- a finished alert (Fixed or Closed) never changes again;
- where the alert was raised (store, product, rack, first time seen) never changes;
- a finished alert says when and how it ended, an escalated one says why, and a closed one
  carries a written reason.
"""

from alembic import op

revision = "0006"
down_revision = "0005"
branch_labels = None
depends_on = None

STATEMENTS = [
    """
    CREATE TABLE shelf_alert (
        alert_id       uuid PRIMARY KEY DEFAULT gen_random_uuid(),
        store_id       text NOT NULL,
        sku_id         uuid NOT NULL REFERENCES sku (sku_id),
        found_lane_id  uuid NOT NULL REFERENCES lane (lane_id),
        quantity       integer NOT NULL CHECK (quantity BETWEEN 1 AND 1000),
        state          text NOT NULL DEFAULT 'Open'
                       CHECK (state IN ('Open', 'Escalated', 'Fixed', 'Closed')),
        first_seen     timestamptz NOT NULL,
        last_seen      timestamptz NOT NULL,
        escalated_at   timestamptz,
        escalated_why  text,
        resolved_at    timestamptz,
        resolved_by    uuid REFERENCES user_account (user_id),
        resolution     text CHECK (resolution IN
                       ('moved_back', 'camera_saw_it_gone', 'not_found', 'manager_closed')),
        note           text CHECK (length(note) <= 500),
        CHECK (last_seen >= first_seen),
        CHECK (state <> 'Escalated' OR (escalated_at IS NOT NULL AND escalated_why IS NOT NULL)),
        CHECK (state <> 'Open' OR escalated_at IS NULL),
        CHECK ((state IN ('Fixed', 'Closed')) = (resolved_at IS NOT NULL)),
        CHECK (state <> 'Fixed' OR COALESCE(resolution IN ('moved_back', 'camera_saw_it_gone'), false)),
        CHECK (state <> 'Closed'
               OR (COALESCE(resolution IN ('not_found', 'manager_closed'), false)
                   AND note IS NOT NULL)),
        CHECK (state IN ('Fixed', 'Closed') OR resolution IS NULL)
    )
    """,
    """
    CREATE UNIQUE INDEX shelf_alert_one_live
        ON shelf_alert (store_id, sku_id, found_lane_id) WHERE state IN ('Open', 'Escalated')
    """,
    "CREATE INDEX shelf_alert_store_state_idx ON shelf_alert (store_id, state, first_seen)",
    """
    CREATE FUNCTION shelf_alert_check_change() RETURNS trigger
    LANGUAGE plpgsql AS $$
    BEGIN
        IF OLD.state IN ('Fixed', 'Closed') THEN
            RAISE EXCEPTION USING ERRCODE = 'restrict_violation',
                MESSAGE = 'a finished shelf alert cannot change';
        END IF;
        IF NEW.alert_id <> OLD.alert_id OR NEW.store_id <> OLD.store_id
           OR NEW.sku_id <> OLD.sku_id OR NEW.found_lane_id <> OLD.found_lane_id
           OR NEW.first_seen <> OLD.first_seen THEN
            RAISE EXCEPTION USING ERRCODE = 'restrict_violation',
                MESSAGE = 'where a shelf alert was raised cannot change';
        END IF;
        IF NEW.state = OLD.state THEN
            RETURN NEW;
        END IF;
        IF (OLD.state, NEW.state) IN (
            ('Open', 'Escalated'), ('Open', 'Fixed'), ('Open', 'Closed'),
            ('Escalated', 'Fixed'), ('Escalated', 'Closed')
        ) THEN
            RETURN NEW;
        END IF;
        RAISE EXCEPTION USING ERRCODE = 'check_violation',
            MESSAGE = 'illegal shelf alert change ' || OLD.state || ' to ' || NEW.state;
    END;
    $$
    """,
    """
    CREATE TRIGGER shelf_alert_change
        BEFORE UPDATE ON shelf_alert
        FOR EACH ROW EXECUTE FUNCTION shelf_alert_check_change()
    """,
    # alerts are never deleted: they are the record that a unit was found out of place
    "GRANT SELECT, INSERT, UPDATE ON shelf_alert TO app_user",
]


def upgrade() -> None:
    bind = op.get_bind()
    for statement in STATEMENTS:
        bind.exec_driver_sql(statement)


def downgrade() -> None:
    bind = op.get_bind()
    run = bind.exec_driver_sql
    run("DROP TRIGGER IF EXISTS shelf_alert_change ON shelf_alert")
    run("DROP FUNCTION IF EXISTS shelf_alert_check_change()")
    run("DROP TABLE IF EXISTS shelf_alert")
