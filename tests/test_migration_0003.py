"""Migration 0003 (ledger): constraints, the state-change guard, append-only tables, downgrade."""

import uuid

import psycopg
import pytest
from alembic import command
from psycopg import errors


def _sku(conn):
    return conn.execute(
        "INSERT INTO sku (barcode, name, price) VALUES (%s, 'Lays', 30) RETURNING sku_id",
        (f"89{uuid.uuid4().int % 10**11:011d}",),
    ).fetchone()[0]


def _lane(conn, sku_id=None, store="s1"):
    return conn.execute(
        "INSERT INTO lane (store_id, rack_id, sku_id, opening_stock) VALUES (%s, 'R1', %s, 10) "
        "RETURNING lane_id",
        (store, sku_id or _sku(conn)),
    ).fetchone()[0]


def _event(conn, lane_id=None, before=10, after=9):
    return conn.execute(
        "INSERT INTO shelf_event (lane_id, ts, count_before, count_after, confidence, source) "
        "VALUES (%s, now(), %s, %s, 0.9, 'camera') RETURNING event_id",
        (lane_id or _lane(conn), before, after),
    ).fetchone()[0]


def _entry(conn, event_id=None, unit_no=1):
    return conn.execute(
        "INSERT INTO ledger_entry (event_id, unit_no) VALUES (%s, %s) RETURNING entry_id",
        (event_id or _event(conn), unit_no),
    ).fetchone()[0]


def _user(conn):
    return conn.execute(
        "INSERT INTO user_account (username, role, store_id, password_hash) "
        "VALUES (%s, 'manager', 's1', 'x') RETURNING user_id",
        (f"m{uuid.uuid4().hex[:8]}",),
    ).fetchone()[0]


def _movement(conn, kind="receive", lane_id=None, quantity=5, note=None):
    sku_id = _sku(conn)
    return conn.execute(
        "INSERT INTO stock_movement (store_id, sku_id, lane_id, kind, quantity, note, created_by, "
        "occurred_at) VALUES ('s1', %s, %s, %s, %s, %s, %s, now()) RETURNING movement_id",
        (sku_id, lane_id, kind, quantity, note, _user(conn)),
    ).fetchone()[0]


# ------------------------------------------------------------ units per event


def test_an_event_can_have_several_units_but_each_unit_once(owner_conn):
    event_id = _event(owner_conn, before=10, after=7)
    for unit in (1, 2, 3):
        _entry(owner_conn, event_id, unit)
    with pytest.raises(errors.UniqueViolation):
        _entry(owner_conn, event_id, 2)


def test_unit_numbers_start_at_one(owner_conn):
    with pytest.raises(errors.CheckViolation):
        _entry(owner_conn, unit_no=0)


# --------------------------------------------------------------- entry states


def test_finished_entries_need_a_finish_time_and_open_ones_must_not_have_one(owner_conn):
    for state in ("Cleared", "Returned"):
        with pytest.raises(errors.CheckViolation):
            owner_conn.execute(
                "INSERT INTO ledger_entry (event_id, state) VALUES (%s, %s)",
                (_event(owner_conn), state),
            )
        owner_conn.rollback()
    with pytest.raises(errors.CheckViolation):
        owner_conn.execute(
            "INSERT INTO ledger_entry (event_id, state, resolved_at) VALUES (%s, 'Pending', now())",
            (_event(owner_conn),),
        )


def test_misplaced_entries_must_say_where(owner_conn):
    with pytest.raises(errors.CheckViolation):
        owner_conn.execute(
            "INSERT INTO ledger_entry (event_id, state) VALUES (%s, 'Misplaced')",
            (_event(owner_conn),),
        )


ALLOWED = [
    ("Pending", "Cleared"),
    ("Pending", "Returned"),
    ("Pending", "Misplaced"),
    ("Pending", "OpenCase"),
    ("Misplaced", "Returned"),
    ("OpenCase", "Cleared"),
    ("OpenCase", "Returned"),
]
ALL_STATES = ["Pending", "Cleared", "Returned", "Misplaced", "OpenCase"]
FORBIDDEN = [(a, b) for a in ALL_STATES for b in ALL_STATES if a != b and (a, b) not in ALLOWED]


def _put_in_state(conn, state):
    """Create an entry that is already in `state` (inserted directly, no change involved)."""
    lane_id = _lane(conn)
    finished = "now()" if state in ("Cleared", "Returned") else "NULL"
    return conn.execute(
        f"INSERT INTO ledger_entry (event_id, state, resolved_at, misplaced_lane_id) "
        f"VALUES (%s, %s, {finished}, %s) RETURNING entry_id",
        (_event(conn, lane_id), state, lane_id if state == "Misplaced" else None),
    ).fetchone()[0]


def _change(conn, entry_id, target):
    finished = "now()" if target in ("Cleared", "Returned") else "NULL"
    lane_id = conn.execute("SELECT lane_id FROM lane LIMIT 1").fetchone()[0]
    conn.execute(
        f"UPDATE ledger_entry SET state = %s, resolved_at = {finished}, "
        "misplaced_lane_id = COALESCE(misplaced_lane_id, %s) WHERE entry_id = %s",
        (target, lane_id if target == "Misplaced" else None, entry_id),
    )


@pytest.mark.parametrize(("source", "target"), ALLOWED)
def test_allowed_state_changes_work(owner_conn, source, target):
    entry_id = _put_in_state(owner_conn, source)
    _change(owner_conn, entry_id, target)


@pytest.mark.parametrize(("source", "target"), FORBIDDEN)
def test_forbidden_state_changes_are_refused_even_for_the_owner(owner_conn, source, target):
    entry_id = _put_in_state(owner_conn, source)
    with pytest.raises(errors.CheckViolation, match="illegal ledger_entry change"):
        _change(owner_conn, entry_id, target)


def test_app_user_cannot_reopen_a_cleared_entry(app_conn):
    event_id = _event(app_conn)
    entry_id = app_conn.execute(
        "INSERT INTO ledger_entry (event_id, state, resolved_at) VALUES (%s, 'Cleared', now()) "
        "RETURNING entry_id",
        (event_id,),
    ).fetchone()[0]
    with pytest.raises(errors.CheckViolation):
        app_conn.execute(
            "UPDATE ledger_entry SET state = 'Pending', resolved_at = NULL WHERE entry_id = %s",
            (entry_id,),
        )


# --------------------------------------------------------------- stock movement


def test_movement_kinds_and_lanes_must_agree(owner_conn):
    lane_id = _lane(owner_conn)
    _movement(owner_conn, "receive")
    _movement(owner_conn, "restock", lane_id)
    _movement(owner_conn, "pull_back", lane_id)
    _movement(owner_conn, "write_off_godown", note="expired")
    _movement(owner_conn, "write_off_rack", lane_id, note="crushed")
    for kind, lane in [("receive", lane_id), ("restock", None), ("pull_back", None)]:
        with pytest.raises(errors.CheckViolation):
            _movement(owner_conn, kind, lane)
        owner_conn.rollback()
        lane_id = _lane(owner_conn)


def test_write_off_needs_a_reason(owner_conn):
    for note in (None, "", "   "):
        with pytest.raises(errors.CheckViolation):
            _movement(owner_conn, "write_off_godown", note=note)
        owner_conn.rollback()


def test_movement_quantity_must_be_positive_and_kind_known(owner_conn):
    with pytest.raises(errors.CheckViolation):
        _movement(owner_conn, quantity=0)
    owner_conn.rollback()
    with pytest.raises(errors.CheckViolation):
        _movement(owner_conn, "teleport")


def test_movements_cannot_be_changed_or_removed_by_anyone(owner_conn, app_conn):
    movement_id = _movement(owner_conn)
    # rolled back after each refusal, so the row is added again for the next check
    with pytest.raises(errors.RestrictViolation, match="append-only"):
        owner_conn.execute("UPDATE stock_movement SET quantity = 99")
    owner_conn.rollback()
    movement_id = _movement(owner_conn)
    with pytest.raises(errors.RestrictViolation):
        owner_conn.execute("DELETE FROM stock_movement WHERE movement_id = %s", (movement_id,))
    owner_conn.rollback()
    with pytest.raises(errors.RestrictViolation):
        owner_conn.execute("TRUNCATE stock_movement")
    with pytest.raises(errors.InsufficientPrivilege):
        app_conn.execute("UPDATE stock_movement SET quantity = 99")
    app_conn.rollback()
    with pytest.raises(errors.InsufficientPrivilege):
        app_conn.execute("DELETE FROM stock_movement")


def _audit_row(conn, **overrides):
    values = {
        "status": "ok",
        "shelf_observed": 5,
        "gap": 0,
        "unexplained": 0,
        "unresolved_units": 0,
    }
    values.update(overrides)
    return conn.execute(
        "INSERT INTO stock_audit (run_id, store_id, sku_id, ran_at, godown_stock, shelf_expected, "
        "shelf_observed, gap, unresolved_units, unexplained, status) "
        "VALUES (%s, 's1', %s, now(), 10, 5, %s, %s, %s, %s, %s) RETURNING audit_id",
        (
            uuid.uuid4(),
            _sku(conn),
            values["shelf_observed"],
            values["gap"],
            values["unresolved_units"],
            values["unexplained"],
            values["status"],
        ),
    ).fetchone()[0]


def test_audit_rows_follow_their_rules(owner_conn):
    _audit_row(owner_conn)
    _audit_row(owner_conn, status="incomplete", shelf_observed=None, gap=None, unexplained=None)
    for bad in (
        {"status": "incomplete"},  # incomplete must have no counts
        {"status": "ok", "shelf_observed": None},  # complete must have counts
        {"status": "bogus"},
        {"unresolved_units": -1},
        {"gap": None},  # gap and count go together
    ):
        owner_conn.rollback()
        with pytest.raises(errors.CheckViolation):
            _audit_row(owner_conn, **bad)


def test_audit_results_cannot_be_changed_or_removed(owner_conn, app_conn):
    _audit_row(owner_conn)
    with pytest.raises(errors.RestrictViolation):
        owner_conn.execute("UPDATE stock_audit SET status = 'ok'")
    owner_conn.rollback()
    _audit_row(owner_conn)
    with pytest.raises(errors.RestrictViolation):
        owner_conn.execute("DELETE FROM stock_audit")
    owner_conn.rollback()
    with pytest.raises(errors.RestrictViolation):
        owner_conn.execute("TRUNCATE stock_audit")
    with pytest.raises(errors.InsufficientPrivilege):
        app_conn.execute("DELETE FROM stock_audit")


def test_app_user_can_add_and_read_but_public_has_nothing(app_conn, owner_conn):
    app_conn.execute("SELECT count(*) FROM stock_movement")
    app_conn.execute("SELECT count(*) FROM stock_audit")
    for table in ("stock_movement", "stock_audit"):
        n = owner_conn.execute(
            "SELECT count(*) FROM information_schema.role_table_grants "
            "WHERE table_name = %s AND grantee = 'PUBLIC'",
            (table,),
        ).fetchone()[0]
        assert n == 0


def test_events_get_an_exact_order(owner_conn):
    lane_id = _lane(owner_conn)
    first, second = _event(owner_conn, lane_id), _event(owner_conn, lane_id, 9, 8)
    seqs = [
        r[0]
        for r in owner_conn.execute(
            "SELECT seq FROM shelf_event WHERE event_id IN (%s, %s) ORDER BY seq", (first, second)
        ).fetchall()
    ]
    assert seqs[0] < seqs[1]
    with pytest.raises(errors.GeneratedAlways):
        owner_conn.execute("UPDATE shelf_event SET seq = 1")


# ------------------------------------------------------------------ downgrade


def test_downgrade_to_0002_keeps_what_fits_and_upgrade_returns(alembic_cfg, owner_url):
    command.downgrade(alembic_cfg, "0003")  # data below is written in the 0003 layout
    with psycopg.connect(owner_url) as conn:
        lane_id = _lane(conn)
        event_id = _event(conn, lane_id, 10, 8)
        first = _entry(conn, event_id, 1)
        second = _entry(conn, event_id, 2)  # cannot exist in the older layout
        misplaced = conn.execute(
            "INSERT INTO ledger_entry (event_id, state, misplaced_lane_id) "
            "VALUES (%s, 'Misplaced', %s) RETURNING entry_id",
            (_event(conn, lane_id, 8, 7), lane_id),
        ).fetchone()[0]
        case_id = conn.execute(
            "INSERT INTO case_record (entry_id, reason) VALUES (%s, 'review needed') "
            "RETURNING case_id",
            (second,),
        ).fetchone()[0]
        conn.execute("UPDATE ledger_entry SET case_id = %s WHERE entry_id = %s", (case_id, first))
    command.downgrade(alembic_cfg, "0002")
    with psycopg.connect(owner_url) as conn:
        rows = dict(
            conn.execute(
                "SELECT entry_id, state FROM ledger_entry WHERE entry_id IN (%s, %s, %s)",
                (first, second, misplaced),
            ).fetchall()
        )
        assert rows == {first: "Pending", misplaced: "Pending"}  # unit 2 gone, Misplaced reopened
        assert conn.execute(
            "SELECT count(*) FROM case_record WHERE case_id = %s", (case_id,)
        ).fetchone() == (0,)
        assert conn.execute(
            "SELECT count(*) FROM pg_proc WHERE proname IN "
            "('append_only_block_change', 'ledger_entry_check_transition')"
        ).fetchone() == (0,)
    command.upgrade(alembic_cfg, "head")
