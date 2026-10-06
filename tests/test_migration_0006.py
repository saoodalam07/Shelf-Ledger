"""Migration 0006 (shelf alerts): state rules, one live alert per product and rack, downgrade."""

import uuid

import psycopg
import pytest
from alembic import command
from psycopg import errors


def _parts(conn):
    store = f"m-{uuid.uuid4().hex[:8]}"
    user = conn.execute(
        "INSERT INTO user_account (username, role, store_id, password_hash) "
        "VALUES (%s, 'floor_staff', %s, 'x') RETURNING user_id",
        (f"u{uuid.uuid4().hex[:8]}", store),
    ).fetchone()[0]
    sku = conn.execute(
        "INSERT INTO sku (barcode, name, price) VALUES (%s, 'x', 5) RETURNING sku_id",
        (f"89{uuid.uuid4().int % 10**11:011d}",),
    ).fetchone()[0]
    lane = conn.execute(
        "INSERT INTO lane (store_id, rack_id, sku_id, opening_stock) VALUES (%s, 'R1', "
        "(SELECT sku_id FROM sku ORDER BY random() LIMIT 1), 0) RETURNING lane_id",
        (store,),
    ).fetchone()[0]
    return store, user, sku, lane


def _alert(conn, parts, kind="Open", **extra):
    store, user, sku, lane = parts
    columns = {
        "store_id": store,
        "sku_id": sku,
        "found_lane_id": lane,
        "quantity": 1,
        "state": kind,
        "first_seen": "2026-10-07 10:00+00",
        "last_seen": "2026-10-07 10:00+00",
    }
    if kind == "Escalated":
        columns.update(escalated_at="2026-10-07 10:30+00", escalated_why="not found")
    if kind == "Fixed":
        columns.update(resolved_at="2026-10-07 10:05+00", resolution="moved_back")
    if kind == "Closed":
        columns.update(resolved_at="2026-10-07 10:05+00", resolution="manager_closed", note="ok")
    columns.update(extra)
    names = ", ".join(columns)
    marks = ", ".join(["%s"] * len(columns))
    return conn.execute(
        f"INSERT INTO shelf_alert ({names}) VALUES ({marks}) RETURNING alert_id",
        list(columns.values()),
    ).fetchone()[0]


def _set(conn, alert, **columns):
    sets = ", ".join(f"{name} = %s" for name in columns)
    conn.execute(f"UPDATE shelf_alert SET {sets} WHERE alert_id = %s", [*columns.values(), alert])


@pytest.mark.parametrize("state", ["Open", "Escalated", "Fixed", "Closed"])
def test_every_state_can_be_stored(owner_conn, state):
    _alert(owner_conn, _parts(owner_conn), state)


@pytest.mark.parametrize(
    "extra",
    [
        {"quantity": 0},
        {"quantity": 1001},
        {"state": "Sleeping"},
        {"last_seen": "2026-10-07 09:00+00"},  # before it was first seen
        {"state": "Escalated"},  # no time and no reason
        {"escalated_at": "2026-10-07 10:30+00"},  # an Open alert is not escalated
        {"state": "Fixed"},  # no finish time
        {"state": "Fixed", "resolved_at": "2026-10-07 10:05+00"},  # no resolution
        {"state": "Fixed", "resolved_at": "2026-10-07 10:05+00", "resolution": "not_found"},
        {"state": "Closed", "resolved_at": "2026-10-07 10:05+00", "resolution": "manager_closed"},
        {"state": "Closed", "resolved_at": "2026-10-07 10:05+00", "resolution": "moved_back"},
        {"resolved_at": "2026-10-07 10:05+00"},  # an Open alert is not finished
        {"resolution": "moved_back"},
        {"note": "x" * 501},
    ],
)
def test_impossible_alerts_are_refused(owner_conn, extra):
    parts = _parts(owner_conn)
    with pytest.raises((errors.CheckViolation, errors.NotNullViolation)), owner_conn.transaction():
        _alert(owner_conn, parts, **extra)


def test_only_one_live_alert_per_product_and_rack(owner_conn):
    parts = _parts(owner_conn)
    first = _alert(owner_conn, parts)
    with pytest.raises(errors.UniqueViolation), owner_conn.transaction():
        _alert(owner_conn, parts)
    with pytest.raises(errors.UniqueViolation), owner_conn.transaction():
        _alert(owner_conn, parts, "Escalated")
    parts = _parts(owner_conn)
    _alert(owner_conn, parts, "Fixed")  # a finished one does not block a new one
    _alert(owner_conn, parts)
    assert first


@pytest.mark.parametrize(
    ("old", "new", "extra"),
    [
        ("Open", "Escalated", {"escalated_at": "2026-10-07 10:30+00", "escalated_why": "x"}),
        ("Open", "Fixed", {"resolved_at": "2026-10-07 11:00+00", "resolution": "moved_back"}),
        (
            "Open",
            "Closed",
            {"resolved_at": "2026-10-07 11:00+00", "resolution": "manager_closed", "note": "ok"},
        ),
        ("Escalated", "Fixed", {"resolved_at": "2026-10-07 11:00+00", "resolution": "moved_back"}),
        (
            "Escalated",
            "Closed",
            {"resolved_at": "2026-10-07 11:00+00", "resolution": "not_found", "note": "ok"},
        ),
    ],
)
def test_the_allowed_state_changes_work(owner_conn, old, new, extra):
    alert = _alert(owner_conn, _parts(owner_conn), old)
    _set(owner_conn, alert, state=new, **extra)


def test_escalated_cannot_go_back_to_open(owner_conn):
    alert = _alert(owner_conn, _parts(owner_conn), "Escalated")
    with pytest.raises((errors.CheckViolation, errors.RestrictViolation)):
        _set(owner_conn, alert, state="Open", escalated_at=None, escalated_why=None)


@pytest.mark.parametrize("state", ["Fixed", "Closed"])
def test_a_finished_alert_never_changes(owner_conn, state):
    alert = _alert(owner_conn, _parts(owner_conn), state)
    with pytest.raises(errors.RestrictViolation), owner_conn.transaction():
        _set(owner_conn, alert, quantity=2)
    with pytest.raises(errors.RestrictViolation), owner_conn.transaction():
        _set(owner_conn, alert, state="Open")


@pytest.mark.parametrize("column", ["store_id", "sku_id", "found_lane_id", "first_seen"])
def test_where_an_alert_was_raised_never_changes(owner_conn, column):
    parts = _parts(owner_conn)
    other = _parts(owner_conn)
    alert = _alert(owner_conn, parts)
    value = {
        "store_id": "elsewhere",
        "sku_id": other[2],
        "found_lane_id": other[3],
        "first_seen": "2026-10-07 09:00+00",
    }[column]
    with pytest.raises(errors.RestrictViolation):
        _set(owner_conn, alert, **{column: value})


def test_the_app_can_read_add_and_update_alerts_but_never_delete_them(owner_conn, app_conn):
    parts = _parts(owner_conn)
    owner_conn.commit()
    alert = app_conn.execute(
        "INSERT INTO shelf_alert (store_id, sku_id, found_lane_id, quantity, first_seen, "
        "last_seen) VALUES (%s, %s, %s, 1, now(), now()) RETURNING alert_id",
        (parts[0], parts[2], parts[3]),
    ).fetchone()[0]
    app_conn.execute("UPDATE shelf_alert SET quantity = 2 WHERE alert_id = %s", (alert,))
    with pytest.raises(errors.InsufficientPrivilege):
        app_conn.execute("DELETE FROM shelf_alert WHERE alert_id = %s", (alert,))
    app_conn.rollback()
    with pytest.raises(errors.InsufficientPrivilege):
        app_conn.execute("TRUNCATE shelf_alert")


def test_downgrade_to_0005_and_back(alembic_cfg, owner_url):
    command.downgrade(alembic_cfg, "0005")
    with psycopg.connect(owner_url) as conn:
        assert conn.execute("SELECT to_regclass('shelf_alert')").fetchone() == (None,)
        assert conn.execute(
            "SELECT count(*) FROM pg_proc WHERE proname = 'shelf_alert_check_change'"
        ).fetchone() == (0,)
    command.upgrade(alembic_cfg, "head")
    with psycopg.connect(owner_url) as conn:
        assert conn.execute("SELECT to_regclass('shelf_alert')").fetchone() != (None,)
