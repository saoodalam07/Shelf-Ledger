"""initial schema

Revision ID: 0001
Revises:
Create Date: 2026-10-04

Foundation schema for ShelfLedger (SRS section 8). No business logic.
Privacy by design: person_track holds an anonymous random ID only, and no table
holds card numbers.
Security by design: app_user gets least-privilege grants, and audit_log is
append-only (no UPDATE, DELETE or TRUNCATE for app_user, plus a trigger that
blocks them for every role).
"""

from alembic import op

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None

TABLES_IN_CREATE_ORDER = [
    "sku",
    "lane",
    "device_registry",
    "user_account",
    "trolley_cart",
    "cart_line",
    "pos_bill",
    "pos_line",
    "shelf_event",
    "person_track",
    "line_crossing",
    "ledger_entry",
    "entry_candidate",
    "case_record",
    "evidence",
    "audit_log",
]

STATEMENTS = [
    # ---------------------------------------------------------------- catalog
    """
    CREATE TABLE sku (
        sku_id      uuid PRIMARY KEY DEFAULT gen_random_uuid(),
        barcode     text NOT NULL UNIQUE,
        name        text NOT NULL,
        price       numeric(12,2) NOT NULL CHECK (price >= 0),
        created_at  timestamptz NOT NULL DEFAULT now()
    )
    """,
    """
    CREATE TABLE lane (
        lane_id        uuid PRIMARY KEY DEFAULT gen_random_uuid(),
        store_id       text NOT NULL,
        rack_id        text NOT NULL,
        sku_id         uuid NOT NULL REFERENCES sku (sku_id),
        radius_m       numeric(5,2) NOT NULL DEFAULT 1.5 CHECK (radius_m > 0),
        opening_stock  integer NOT NULL DEFAULT 0 CHECK (opening_stock >= 0),
        created_at     timestamptz NOT NULL DEFAULT now()
    )
    """,
    "CREATE INDEX lane_sku_idx ON lane (sku_id)",
    "CREATE INDEX lane_store_rack_idx ON lane (store_id, rack_id)",
    # ------------------------------------------------------ devices and users
    """
    CREATE TABLE device_registry (
        device_id           uuid PRIMARY KEY DEFAULT gen_random_uuid(),
        device_type         text NOT NULL
            CHECK (device_type IN ('camera', 'edge_server', 'weight_sensor', 'distance_sensor')),
        name                text NOT NULL UNIQUE,
        status              text NOT NULL DEFAULT 'active'
            CHECK (status IN ('active', 'degraded', 'revoked')),
        certificate_expiry  timestamptz,
        created_at          timestamptz NOT NULL DEFAULT now()
    )
    """,
    """
    CREATE TABLE user_account (
        user_id        uuid PRIMARY KEY DEFAULT gen_random_uuid(),
        username       text NOT NULL UNIQUE,
        role           text NOT NULL
            CHECK (role IN ('cashier', 'floor_staff', 'manager', 'reviewer', 'admin', 'ml_engineer')),
        store_id       text NOT NULL,
        password_hash  text NOT NULL,
        mfa_enabled    boolean NOT NULL DEFAULT false,
        active         boolean NOT NULL DEFAULT true,
        created_at     timestamptz NOT NULL DEFAULT now()
    )
    """,
    # ------------------------------------------------------- M1 trolley carts
    """
    CREATE TABLE trolley_cart (
        cart_id     uuid PRIMARY KEY DEFAULT gen_random_uuid(),
        trolley_no  integer NOT NULL CHECK (trolley_no > 0),
        state       text NOT NULL DEFAULT 'Open'
            CHECK (state IN ('Open', 'Manual', 'Finalised', 'Paid', 'Closed')),
        opened_at   timestamptz NOT NULL DEFAULT now(),
        closed_at   timestamptz
    )
    """,
    # FR-M1-001: only one live cart per trolley
    """
    CREATE UNIQUE INDEX trolley_cart_one_live_per_trolley
        ON trolley_cart (trolley_no) WHERE state <> 'Closed'
    """,
    """
    CREATE TABLE cart_line (
        line_id           uuid PRIMARY KEY DEFAULT gen_random_uuid(),
        cart_id           uuid NOT NULL REFERENCES trolley_cart (cart_id),
        sku_id            uuid REFERENCES sku (sku_id),
        quantity          integer NOT NULL CHECK (quantity > 0),
        confidence        numeric(4,3) NOT NULL CHECK (confidence BETWEEN 0 AND 1),
        confidence_class  text NOT NULL
            CHECK (confidence_class IN ('High', 'Medium', 'Low', 'Unknown')),
        created_at        timestamptz NOT NULL DEFAULT now(),
        -- an Unknown line has no SKU yet; every other class must have one
        CHECK ((confidence_class = 'Unknown') = (sku_id IS NULL))
    )
    """,
    "CREATE INDEX cart_line_cart_idx ON cart_line (cart_id)",
    # --------------------------------------------------------------- POS feed
    # No card or payment-instrument data is stored: payment stays in the POS.
    """
    CREATE TABLE pos_bill (
        bill_id     uuid PRIMARY KEY DEFAULT gen_random_uuid(),
        external_ref text,
        store_id    text NOT NULL,
        counter_id  text NOT NULL,
        billed_at   timestamptz NOT NULL,
        cart_id     uuid REFERENCES trolley_cart (cart_id)
    )
    """,
    "CREATE INDEX pos_bill_time_idx ON pos_bill (store_id, billed_at)",
    "CREATE INDEX pos_bill_cart_idx ON pos_bill (cart_id)",
    """
    CREATE TABLE pos_line (
        pos_line_id  uuid PRIMARY KEY DEFAULT gen_random_uuid(),
        bill_id      uuid NOT NULL REFERENCES pos_bill (bill_id),
        sku_id       uuid NOT NULL REFERENCES sku (sku_id),
        quantity     integer NOT NULL CHECK (quantity > 0)
    )
    """,
    "CREATE INDEX pos_line_bill_idx ON pos_line (bill_id)",
    "CREATE INDEX pos_line_sku_idx ON pos_line (sku_id)",
    # ----------------------------------------------------- M3 shelf and ledger
    """
    CREATE TABLE shelf_event (
        event_id      uuid PRIMARY KEY DEFAULT gen_random_uuid(),
        lane_id       uuid NOT NULL REFERENCES lane (lane_id),
        ts            timestamptz NOT NULL,
        count_before  integer NOT NULL CHECK (count_before >= 0),
        count_after   integer NOT NULL CHECK (count_after >= 0),
        confidence    numeric(4,3) NOT NULL CHECK (confidence BETWEEN 0 AND 1),
        source        text NOT NULL
            CHECK (source IN ('camera', 'weight_sensor', 'distance_sensor', 'manual', 'simulator')),
        device_id     uuid REFERENCES device_registry (device_id)
    )
    """,
    "CREATE INDEX shelf_event_lane_ts_idx ON shelf_event (lane_id, ts)",
    # Anonymous by design: a random ID per visit. No name, no face data, no link across visits.
    """
    CREATE TABLE person_track (
        track_id    uuid PRIMARY KEY DEFAULT gen_random_uuid(),
        store_id    text NOT NULL,
        first_seen  timestamptz NOT NULL,
        last_seen   timestamptz NOT NULL,
        group_id    uuid,
        CHECK (last_seen >= first_seen)
    )
    """,
    "CREATE INDEX person_track_store_seen_idx ON person_track (store_id, first_seen)",
    """
    CREATE TABLE line_crossing (
        crossing_id  uuid PRIMARY KEY DEFAULT gen_random_uuid(),
        track_id     uuid NOT NULL REFERENCES person_track (track_id) ON DELETE CASCADE,
        line         text NOT NULL CHECK (line IN ('billing', 'exit')),
        direction    text NOT NULL CHECK (direction IN ('inbound', 'outbound')),
        ts           timestamptz NOT NULL
    )
    """,
    "CREATE INDEX line_crossing_track_idx ON line_crossing (track_id, ts)",
    """
    CREATE TABLE ledger_entry (
        entry_id     uuid PRIMARY KEY DEFAULT gen_random_uuid(),
        event_id     uuid NOT NULL UNIQUE REFERENCES shelf_event (event_id),
        state        text NOT NULL DEFAULT 'Pending'
            CHECK (state IN ('Pending', 'Cleared', 'Returned', 'OpenCase')),
        group_id     uuid,
        created_at   timestamptz NOT NULL DEFAULT now(),
        resolved_at  timestamptz
    )
    """,
    "CREATE INDEX ledger_entry_state_idx ON ledger_entry (state)",
    # DR-007: every entry is traceable to the candidate tracks near the lane at the time
    """
    CREATE TABLE entry_candidate (
        entry_id  uuid NOT NULL REFERENCES ledger_entry (entry_id) ON DELETE CASCADE,
        track_id  uuid NOT NULL REFERENCES person_track (track_id) ON DELETE CASCADE,
        rank      integer NOT NULL CHECK (rank > 0),
        score     numeric(5,4) NOT NULL CHECK (score BETWEEN 0 AND 1),
        reason    text,
        PRIMARY KEY (entry_id, track_id)
    )
    """,
    """
    CREATE TABLE case_record (
        case_id     uuid PRIMARY KEY DEFAULT gen_random_uuid(),
        entry_id    uuid NOT NULL REFERENCES ledger_entry (entry_id),
        state       text NOT NULL DEFAULT 'Open'
            CHECK (state IN ('Open', 'InReview', 'Confirmed', 'Dismissed', 'Closed')),
        reason      text NOT NULL,
        decision    text,
        decided_by  uuid REFERENCES user_account (user_id),
        created_at  timestamptz NOT NULL DEFAULT now(),
        updated_at  timestamptz NOT NULL DEFAULT now(),
        -- FR-CS-003: a decision with a reason is required to confirm or dismiss
        CHECK (state NOT IN ('Confirmed', 'Dismissed') OR (decision IS NOT NULL AND decided_by IS NOT NULL))
    )
    """,
    "CREATE INDEX case_record_state_idx ON case_record (state)",
    "CREATE INDEX case_record_entry_idx ON case_record (entry_id)",
    # PRV-RET-001: every clip has an expiry
    """
    CREATE TABLE evidence (
        evidence_id   uuid PRIMARY KEY DEFAULT gen_random_uuid(),
        case_id       uuid NOT NULL REFERENCES case_record (case_id),
        clip_ref      text NOT NULL,
        retain_until  timestamptz NOT NULL,
        created_at    timestamptz NOT NULL DEFAULT now()
    )
    """,
    "CREATE INDEX evidence_retain_idx ON evidence (retain_until)",
    "CREATE INDEX evidence_case_idx ON evidence (case_id)",
    # ------------------------------------------------------------- audit log
    """
    CREATE TABLE audit_log (
        log_id   bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
        user_id  uuid,
        action   text NOT NULL,
        object   text NOT NULL,
        reason   text,
        ts       timestamptz NOT NULL DEFAULT now(),
        ip       inet
    )
    """,
    "CREATE INDEX audit_log_ts_idx ON audit_log (ts)",
    "CREATE INDEX audit_log_user_idx ON audit_log (user_id, ts)",
    """
    CREATE FUNCTION audit_log_block_change() RETURNS trigger
    LANGUAGE plpgsql AS $$
    BEGIN
        RAISE EXCEPTION 'audit_log is append-only' USING ERRCODE = 'restrict_violation';
    END;
    $$
    """,
    """
    CREATE TRIGGER audit_log_no_update_delete
        BEFORE UPDATE OR DELETE ON audit_log
        FOR EACH ROW EXECUTE FUNCTION audit_log_block_change()
    """,
    """
    CREATE TRIGGER audit_log_no_truncate
        BEFORE TRUNCATE ON audit_log
        FOR EACH STATEMENT EXECUTE FUNCTION audit_log_block_change()
    """,
    # ---------------------------------------------------------------- grants
    "REVOKE ALL ON ALL TABLES IN SCHEMA public FROM PUBLIC",
    """
    GRANT SELECT, INSERT, UPDATE ON
        sku, lane, device_registry, user_account, trolley_cart, cart_line,
        pos_bill, pos_line, shelf_event, person_track, line_crossing,
        ledger_entry, entry_candidate, case_record, evidence
    TO app_user
    """,
    # Only data that must be deleted by design (retention, removing a draft line)
    "GRANT DELETE ON evidence, person_track, cart_line TO app_user",
    # Append-only: no UPDATE, DELETE or TRUNCATE for the application role
    "GRANT SELECT, INSERT ON audit_log TO app_user",
]


def upgrade() -> None:
    bind = op.get_bind()
    for statement in STATEMENTS:
        bind.exec_driver_sql(statement)


def downgrade() -> None:
    bind = op.get_bind()
    for table in reversed(TABLES_IN_CREATE_ORDER):
        bind.exec_driver_sql(f"DROP TABLE IF EXISTS {table} CASCADE")
    bind.exec_driver_sql("DROP FUNCTION IF EXISTS audit_log_block_change()")
