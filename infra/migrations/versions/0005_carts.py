"""trolley carts: store, manual mode, bill snapshot, track links, frozen bills

Revision ID: 0005
Revises: 0004
Create Date: 2026-10-06

Supports the cart service. A cart follows one numbered trolley:

    Open (camera builds the bill) -> Finalised (cashier generated it) -> Paid -> Closed
    Open -> Manual (cashier scans everything, camera lines are ignored)

The database keeps these promises, whoever asks:
- a trolley number has only one live cart per store;
- a finalised or paid bill never changes: its lines cannot be added, edited or removed;
- a cart can only move along the allowed paths, and a closed cart never changes again;
- a paid cart always points to the bill that was recorded for it;
- a person-track can be tied to only one unpaid cart at a time, so one customer cannot be
  billed from two trolleys by mistake.
"""

from alembic import op

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None

STATEMENTS = [
    # ---- legacy rows (before the cart service) cannot be finalised: close them
    """
    UPDATE trolley_cart
       SET state = 'Closed', closed_at = COALESCE(closed_at, now())
     WHERE state IN ('Finalised', 'Paid') OR (state = 'Closed' AND closed_at IS NULL)
    """,
    # ---- carts know their store, who opened them, the bill snapshot and how they ended
    """
    ALTER TABLE trolley_cart
        ADD COLUMN store_id text,
        ADD COLUMN manual boolean NOT NULL DEFAULT false,
        ADD COLUMN opened_by uuid REFERENCES user_account (user_id),
        ADD COLUMN finalised_at timestamptz,
        ADD COLUMN finalised_by uuid REFERENCES user_account (user_id),
        ADD COLUMN total numeric(12,2) CHECK (total >= 0),
        ADD COLUMN paid_at timestamptz,
        ADD COLUMN bill_id uuid REFERENCES pos_bill (bill_id),
        ADD COLUMN close_reason text,
        ADD COLUMN late_events integer NOT NULL DEFAULT 0 CHECK (late_events >= 0)
    """,
    """
    UPDATE trolley_cart
       SET store_id = 'legacy',
           close_reason = CASE WHEN state = 'Closed' THEN 'before the cart service' END
    """,
    "UPDATE trolley_cart SET manual = true WHERE state = 'Manual'",
    "ALTER TABLE trolley_cart ALTER COLUMN store_id SET NOT NULL",
    """
    ALTER TABLE trolley_cart
        ADD CONSTRAINT trolley_cart_manual_check CHECK (state <> 'Manual' OR manual),
        ADD CONSTRAINT trolley_cart_closed_check CHECK ((state = 'Closed') = (closed_at IS NOT NULL)),
        ADD CONSTRAINT trolley_cart_reason_check CHECK (
            state <> 'Closed' OR bill_id IS NOT NULL OR close_reason IS NOT NULL
        ),
        ADD CONSTRAINT trolley_cart_bill_check CHECK (
            (state IN ('Open', 'Manual')
                AND finalised_at IS NULL AND finalised_by IS NULL AND total IS NULL
                AND paid_at IS NULL AND bill_id IS NULL)
            OR (state = 'Finalised'
                AND finalised_at IS NOT NULL AND finalised_by IS NOT NULL AND total IS NOT NULL
                AND paid_at IS NULL AND bill_id IS NULL)
            OR (state = 'Paid'
                AND finalised_at IS NOT NULL AND finalised_by IS NOT NULL AND total IS NOT NULL
                AND paid_at IS NOT NULL AND bill_id IS NOT NULL)
            OR state = 'Closed'
        )
    """,
    # a trolley number is per store: two stores can both have trolley 4
    "DROP INDEX trolley_cart_one_live_per_trolley",
    """
    CREATE UNIQUE INDEX trolley_cart_one_live_per_trolley
        ON trolley_cart (store_id, trolley_no) WHERE state <> 'Closed'
    """,
    "CREATE INDEX trolley_cart_store_state_idx ON trolley_cart (store_id, state, opened_at)",
    "CREATE UNIQUE INDEX trolley_cart_bill_idx ON trolley_cart (bill_id) WHERE bill_id IS NOT NULL",
    # ---- only these cart changes are possible, whoever asks
    """
    CREATE FUNCTION trolley_cart_check_change() RETURNS trigger
    LANGUAGE plpgsql AS $$
    BEGIN
        IF OLD.state = 'Closed' THEN
            RAISE EXCEPTION USING ERRCODE = 'restrict_violation',
                MESSAGE = 'a closed cart cannot change';
        END IF;
        IF NEW.cart_id <> OLD.cart_id OR NEW.store_id <> OLD.store_id
           OR NEW.trolley_no <> OLD.trolley_no OR NEW.opened_at <> OLD.opened_at THEN
            RAISE EXCEPTION USING ERRCODE = 'restrict_violation',
                MESSAGE = 'the store, trolley and opening time of a cart cannot change';
        END IF;
        IF OLD.manual AND NOT NEW.manual THEN
            RAISE EXCEPTION USING ERRCODE = 'restrict_violation',
                MESSAGE = 'a cart in manual mode cannot go back to the camera';
        END IF;
        IF NEW.state = OLD.state THEN
            RETURN NEW;
        END IF;
        IF (OLD.state, NEW.state) IN (
            ('Open', 'Manual'), ('Open', 'Finalised'), ('Open', 'Closed'),
            ('Manual', 'Finalised'), ('Manual', 'Closed'),
            ('Finalised', 'Open'), ('Finalised', 'Manual'), ('Finalised', 'Paid'),
            ('Finalised', 'Closed'),
            ('Paid', 'Closed')
        ) THEN
            IF OLD.state = 'Finalised' AND NEW.state = 'Open' AND NEW.manual THEN
                RAISE EXCEPTION USING ERRCODE = 'check_violation',
                    MESSAGE = 'a manual cart reopens as manual';
            END IF;
            IF OLD.state = 'Finalised' AND NEW.state = 'Manual' AND NOT OLD.manual THEN
                RAISE EXCEPTION USING ERRCODE = 'check_violation',
                    MESSAGE = 'only a manual cart reopens as manual';
            END IF;
            RETURN NEW;
        END IF;
        RAISE EXCEPTION USING ERRCODE = 'check_violation',
            MESSAGE = 'illegal cart change ' || OLD.state || ' to ' || NEW.state;
    END;
    $$
    """,
    """
    CREATE TRIGGER trolley_cart_change
        BEFORE UPDATE ON trolley_cart
        FOR EACH ROW EXECUTE FUNCTION trolley_cart_check_change()
    """,
    # ---- lines: who confirmed, what the camera guessed, the price at the time of the bill
    """
    ALTER TABLE cart_line
        ADD COLUMN seq bigint GENERATED ALWAYS AS IDENTITY,
        ADD COLUMN guess_sku_id uuid REFERENCES sku (sku_id),
        ADD COLUMN source text NOT NULL DEFAULT 'camera'
            CHECK (source IN ('camera', 'cashier_scan', 'cashier_fix')),
        ADD COLUMN confirmed_by uuid REFERENCES user_account (user_id),
        ADD COLUMN confirmed_at timestamptz,
        ADD COLUMN unit_price numeric(12,2) CHECK (unit_price >= 0),
        ADD CONSTRAINT cart_line_quantity_max CHECK (quantity <= 1000),
        ADD CONSTRAINT cart_line_confirm_pair CHECK ((confirmed_by IS NULL) = (confirmed_at IS NULL)),
        ADD CONSTRAINT cart_line_cashier_check CHECK (
            source = 'camera' OR (confirmed_by IS NOT NULL AND sku_id IS NOT NULL)
        )
    """,
    # ---- a bill, once finalised, is frozen
    """
    CREATE FUNCTION cart_line_guard() RETURNS trigger
    LANGUAGE plpgsql AS $$
    DECLARE
        cart_state text;
    BEGIN
        IF TG_OP = 'UPDATE' AND NEW.cart_id <> OLD.cart_id THEN
            RAISE EXCEPTION USING ERRCODE = 'restrict_violation',
                MESSAGE = 'a cart line cannot move to another cart';
        END IF;
        SELECT state INTO cart_state FROM trolley_cart
         WHERE cart_id = CASE WHEN TG_OP = 'DELETE' THEN OLD.cart_id ELSE NEW.cart_id END;
        IF cart_state IN ('Open', 'Manual') THEN
            RETURN CASE WHEN TG_OP = 'DELETE' THEN OLD ELSE NEW END;
        END IF;
        -- finished carts may be purged by the retention job
        IF TG_OP = 'DELETE' AND cart_state = 'Closed' THEN
            RETURN OLD;
        END IF;
        RAISE EXCEPTION USING ERRCODE = 'restrict_violation',
            MESSAGE = 'the lines of a finalised, paid or closed cart cannot change';
    END;
    $$
    """,
    """
    CREATE TRIGGER cart_line_frozen
        BEFORE INSERT OR UPDATE OR DELETE ON cart_line
        FOR EACH ROW EXECUTE FUNCTION cart_line_guard()
    """,
    # ---- which anonymous tracks belong to the customer pushing this trolley
    """
    CREATE TABLE cart_track (
        cart_id    uuid NOT NULL REFERENCES trolley_cart (cart_id),
        track_id   uuid NOT NULL REFERENCES person_track (track_id) ON DELETE CASCADE,
        linked_at  timestamptz NOT NULL,
        PRIMARY KEY (cart_id, track_id)
    )
    """,
    "CREATE INDEX cart_track_cart_idx ON cart_track (cart_id)",
    "CREATE INDEX cart_track_track_idx ON cart_track (track_id)",
    """
    CREATE FUNCTION cart_track_guard() RETURNS trigger
    LANGUAGE plpgsql AS $$
    BEGIN
        -- two workers linking the same person at the same moment must see each other
        PERFORM pg_advisory_xact_lock(hashtextextended(NEW.track_id::text, 0));
        IF EXISTS (
            SELECT 1 FROM cart_track t JOIN trolley_cart c ON c.cart_id = t.cart_id
             WHERE t.track_id = NEW.track_id AND t.cart_id <> NEW.cart_id
               AND c.state IN ('Open', 'Manual', 'Finalised')
        ) THEN
            RAISE EXCEPTION USING ERRCODE = 'unique_violation',
                MESSAGE = 'this person is already tied to an unpaid cart';
        END IF;
        RETURN NEW;
    END;
    $$
    """,
    """
    CREATE TRIGGER cart_track_one_unpaid
        BEFORE INSERT ON cart_track
        FOR EACH ROW EXECUTE FUNCTION cart_track_guard()
    """,
    "GRANT SELECT, INSERT ON cart_track TO app_user",
]


def upgrade() -> None:
    bind = op.get_bind()
    for statement in STATEMENTS:
        bind.exec_driver_sql(statement)


def downgrade() -> None:
    bind = op.get_bind()
    run = bind.exec_driver_sql
    run("DROP TABLE IF EXISTS cart_track")
    run("DROP FUNCTION IF EXISTS cart_track_guard()")
    run("DROP TRIGGER IF EXISTS cart_line_frozen ON cart_line")
    run("DROP FUNCTION IF EXISTS cart_line_guard()")
    run(
        "ALTER TABLE cart_line "
        "DROP CONSTRAINT cart_line_cashier_check, DROP CONSTRAINT cart_line_confirm_pair, "
        "DROP CONSTRAINT cart_line_quantity_max, DROP COLUMN unit_price, "
        "DROP COLUMN confirmed_at, DROP COLUMN confirmed_by, DROP COLUMN source, "
        "DROP COLUMN guess_sku_id, DROP COLUMN seq"
    )
    run("DROP TRIGGER IF EXISTS trolley_cart_change ON trolley_cart")
    run("DROP FUNCTION IF EXISTS trolley_cart_check_change()")
    # the old rule had one live cart per trolley number for the whole database: keep only the
    # newest live cart of each number so the old index can be rebuilt
    run(
        "UPDATE trolley_cart c SET state = 'Closed', closed_at = now(), "
        "close_reason = 'downgrade' "
        "WHERE c.state <> 'Closed' AND EXISTS ("
        "SELECT 1 FROM trolley_cart d WHERE d.trolley_no = c.trolley_no AND d.state <> 'Closed' "
        "AND (d.opened_at, d.cart_id) > (c.opened_at, c.cart_id))"
    )
    run("DROP INDEX trolley_cart_bill_idx")
    run("DROP INDEX trolley_cart_store_state_idx")
    run("DROP INDEX trolley_cart_one_live_per_trolley")
    run(
        "CREATE UNIQUE INDEX trolley_cart_one_live_per_trolley "
        "ON trolley_cart (trolley_no) WHERE state <> 'Closed'"
    )
    run(
        "ALTER TABLE trolley_cart "
        "DROP CONSTRAINT trolley_cart_bill_check, DROP CONSTRAINT trolley_cart_reason_check, "
        "DROP CONSTRAINT trolley_cart_closed_check, DROP CONSTRAINT trolley_cart_manual_check, "
        "DROP COLUMN late_events, DROP COLUMN close_reason, DROP COLUMN bill_id, "
        "DROP COLUMN paid_at, DROP COLUMN total, DROP COLUMN finalised_by, "
        "DROP COLUMN finalised_at, DROP COLUMN opened_by, DROP COLUMN manual, "
        "DROP COLUMN store_id"
    )
