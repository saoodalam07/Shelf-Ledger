"""The migration applies on an empty database and rolls back cleanly."""

import psycopg
from alembic import command

EXPECTED_TABLES = {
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
    "user_session",
    "event_nonce",
    "stock_movement",
    "stock_audit",
    "cart_track",
    "shelf_alert",
    "track_handoff",
    "user_mfa",
    "mfa_recovery_code",
}


def _tables(url: str) -> set[str]:
    with psycopg.connect(url) as conn:
        rows = conn.execute(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema = 'public' AND table_type = 'BASE TABLE'"
        ).fetchall()
    return {r[0] for r in rows} - {"alembic_version"}


def test_upgrade_and_downgrade_cycle(alembic_cfg, owner_url):
    command.downgrade(alembic_cfg, "base")
    assert _tables(owner_url) == set()

    command.upgrade(alembic_cfg, "head")
    assert _tables(owner_url) == EXPECTED_TABLES

    command.downgrade(alembic_cfg, "base")
    assert _tables(owner_url) == set()

    # leave the database migrated for any test that runs after this one
    command.upgrade(alembic_cfg, "head")
    assert _tables(owner_url) == EXPECTED_TABLES


def test_downgrade_removes_audit_function(alembic_cfg, owner_url):
    command.downgrade(alembic_cfg, "base")
    with psycopg.connect(owner_url) as conn:
        n = conn.execute(
            "SELECT count(*) FROM pg_proc WHERE proname = 'audit_log_block_change'"
        ).fetchone()[0]
    assert n == 0
    command.upgrade(alembic_cfg, "head")
