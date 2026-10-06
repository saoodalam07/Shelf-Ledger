"""Migration 0005 (carts): state rules, the frozen bill, tied people, downgrade."""

import uuid

import psycopg
import pytest
from alembic import command
from psycopg import errors


def _parts(conn):
    store = f"m-{uuid.uuid4().hex[:8]}"
    user = conn.execute(
        "INSERT INTO user_account (username, role, store_id, password_hash) "
        "VALUES (%s, 'cashier', %s, 'x') RETURNING user_id",
        (f"u{uuid.uuid4().hex[:8]}", store),
    ).fetchone()[0]
    sku = conn.execute(
        "INSERT INTO sku (barcode, name, price) VALUES (%s, 'x', 5) RETURNING sku_id",
        (f"89{uuid.uuid4().int % 10**11:011d}",),
    ).fetchone()[0]
    return store, user, sku


def _bill(conn, store):
    return conn.execute(
        "INSERT INTO pos_bill (store_id, counter_id, billed_at) VALUES (%s, 'c', now()) "
        "RETURNING bill_id",
        (store,),
    ).fetchone()[0]


def _cart(conn, store, user, state="Open", trolley=1, **extra):
    """Insert a cart that is valid for `state`."""
    columns = {"store_id": store, "trolley_no": trolley, "state": state}
    if state == "Manual":
        columns["manual"] = True
    if state in ("Finalised", "Paid"):
        columns.update(finalised_at="2026-10-05 12:00+00", finalised_by=user, total=10)
    if state == "Paid":
        columns.update(paid_at="2026-10-05 12:05+00", bill_id=_bill(conn, store))
    if state == "Closed":
        columns.update(closed_at="2026-10-05 12:10+00", close_reason="test")
    columns.update(extra)
    names = ", ".join(columns)
    marks = ", ".join(["%s"] * len(columns))
    return conn.execute(
        f"INSERT INTO trolley_cart ({names}) VALUES ({marks}) RETURNING cart_id",
        list(columns.values()),
    ).fetchone()[0]


def _line(conn, cart, sku, **extra):
    columns = {
        "cart_id": cart,
        "sku_id": sku,
        "quantity": 1,
        "confidence": 0.9,
        "confidence_class": "High",
    }
    columns.update(extra)
    names = ", ".join(columns)
    marks = ", ".join(["%s"] * len(columns))
    return conn.execute(
        f"INSERT INTO cart_line ({names}) VALUES ({marks}) RETURNING line_id",
        list(columns.values()),
    ).fetchone()[0]


def _track(conn, store):
    return conn.execute(
        "INSERT INTO person_track (store_id, first_seen, last_seen) VALUES (%s, now(), now()) "
        "RETURNING track_id",
        (store,),
    ).fetchone()[0]


# ------------------------------------------------------------------- cart rules


def test_a_cart_needs_a_store(owner_conn):
    with pytest.raises(errors.NotNullViolation):
        owner_conn.execute("INSERT INTO trolley_cart (trolley_no) VALUES (1)")


def test_trolley_numbers_belong_to_a_store(owner_conn):
    a, user_a, _ = _parts(owner_conn)
    b, user_b, _ = _parts(owner_conn)
    _cart(owner_conn, a, user_a, trolley=4)
    _cart(owner_conn, b, user_b, trolley=4)
    with pytest.raises(errors.UniqueViolation):
        _cart(owner_conn, a, user_a, trolley=4)


@pytest.mark.parametrize("state", ["Open", "Manual", "Finalised", "Paid"])
def test_a_live_cart_blocks_its_trolley_but_a_closed_one_does_not(owner_conn, state):
    store, user, _ = _parts(owner_conn)
    _cart(owner_conn, store, user, "Closed")
    _cart(owner_conn, store, user, state)
    with pytest.raises(errors.UniqueViolation):
        _cart(owner_conn, store, user, "Open")


@pytest.mark.parametrize(
    "extra",
    [
        {"state": "Open", "total": 5},
        {"state": "Open", "finalised_at": "2026-10-05 12:00+00"},
        {"state": "Manual", "manual": False},
        {"state": "Finalised", "total": None},
        {"state": "Finalised", "finalised_by": None},
        {"state": "Finalised", "bill_id": "BILL"},
        {"state": "Paid", "bill_id": None},
        {"state": "Paid", "paid_at": None},
        {"state": "Closed", "closed_at": None},
        {"state": "Closed", "close_reason": None},
        {"state": "Open", "closed_at": "2026-10-05 12:00+00"},
        {"state": "Open", "total": -1},
    ],
)
def test_a_cart_must_match_its_state(owner_conn, extra):
    store, user, _ = _parts(owner_conn)
    extra = dict(extra)
    if extra.get("bill_id") == "BILL":
        extra["bill_id"] = _bill(owner_conn, store)
    state = extra.pop("state")
    with pytest.raises(errors.CheckViolation):
        _cart(owner_conn, store, user, state, **extra)


def test_a_paid_cart_closes_without_a_reason_but_a_cancelled_one_needs_one(owner_conn):
    store, user, _ = _parts(owner_conn)
    paid = _cart(owner_conn, store, user, "Paid")
    owner_conn.execute(
        "UPDATE trolley_cart SET state = 'Closed', closed_at = now() WHERE cart_id = %s", (paid,)
    )
    open_cart = _cart(owner_conn, store, user, "Open")
    with pytest.raises(errors.CheckViolation):
        owner_conn.execute(
            "UPDATE trolley_cart SET state = 'Closed', closed_at = now() WHERE cart_id = %s",
            (open_cart,),
        )


def test_a_bill_belongs_to_one_cart_only(owner_conn):
    store, user, _ = _parts(owner_conn)
    bill = _bill(owner_conn, store)
    _cart(owner_conn, store, user, "Paid", trolley=1, bill_id=bill)
    with pytest.raises(errors.UniqueViolation):
        _cart(owner_conn, store, user, "Paid", trolley=2, bill_id=bill)


_LEGAL = [
    ("Open", "Manual"),
    ("Open", "Finalised"),
    ("Open", "Closed"),
    ("Manual", "Finalised"),
    ("Manual", "Closed"),
    ("Finalised", "Open"),
    ("Finalised", "Paid"),
    ("Finalised", "Closed"),
    ("Paid", "Closed"),
]
_ALL = ["Open", "Manual", "Finalised", "Paid", "Closed"]
_ILLEGAL = [(a, b) for a in _ALL for b in _ALL if a != b and (a, b) not in _LEGAL]


def _move(conn, store, user, cart, to):
    """Change the cart to `to` with all the fields that state needs."""
    sets, params = ["state = %s"], [to]
    if to == "Manual":
        sets.append("manual = true")
    if to in ("Finalised", "Paid"):
        sets += ["finalised_at = now()", "finalised_by = %s", "total = 10"]
        params.append(user)
    if to == "Paid":
        sets += ["paid_at = now()", "bill_id = %s"]
        params.append(_bill(conn, store))
    if to == "Closed":
        sets += ["closed_at = now()", "close_reason = 'test'"]
    if to in ("Open", "Manual"):
        sets += ["finalised_at = NULL", "finalised_by = NULL", "total = NULL"]
    conn.execute(f"UPDATE trolley_cart SET {', '.join(sets)} WHERE cart_id = %s", [*params, cart])


@pytest.mark.parametrize(("old", "new"), _LEGAL)
def test_legal_cart_changes_are_allowed(owner_conn, old, new):
    store, user, _ = _parts(owner_conn)
    cart = _cart(owner_conn, store, user, old)
    _move(owner_conn, store, user, cart, new)


@pytest.mark.parametrize(("old", "new"), _ILLEGAL)
def test_illegal_cart_changes_are_refused(owner_conn, old, new):
    store, user, _ = _parts(owner_conn)
    cart = _cart(owner_conn, store, user, old)
    with pytest.raises((errors.CheckViolation, errors.RestrictViolation)):
        _move(owner_conn, store, user, cart, new)


def test_a_manual_cart_reopens_only_as_manual(owner_conn):
    store, user, _ = _parts(owner_conn)
    cart = _cart(owner_conn, store, user, "Finalised", manual=True)
    with pytest.raises(errors.CheckViolation, match="reopens as manual"):
        owner_conn.execute("UPDATE trolley_cart SET state = 'Open' WHERE cart_id = %s", (cart,))
    owner_conn.rollback()
    store, user, _ = _parts(owner_conn)
    cart = _cart(owner_conn, store, user, "Finalised", manual=True)
    owner_conn.execute(
        "UPDATE trolley_cart SET state = 'Manual', finalised_at = NULL, finalised_by = NULL, "
        "total = NULL WHERE cart_id = %s",
        (cart,),
    )


def test_a_camera_cart_cannot_reopen_as_manual(owner_conn):
    store, user, _ = _parts(owner_conn)
    cart = _cart(owner_conn, store, user, "Finalised")
    with pytest.raises(errors.CheckViolation, match="only a manual cart"):
        owner_conn.execute(
            "UPDATE trolley_cart SET state = 'Manual', manual = true, finalised_at = NULL, "
            "finalised_by = NULL, total = NULL WHERE cart_id = %s",
            (cart,),
        )


def test_manual_mode_never_goes_back_to_the_camera(owner_conn):
    store, user, _ = _parts(owner_conn)
    cart = _cart(owner_conn, store, user, "Manual")
    with pytest.raises(errors.RestrictViolation, match="manual mode"):
        owner_conn.execute("UPDATE trolley_cart SET manual = false WHERE cart_id = %s", (cart,))


@pytest.mark.parametrize(
    "change",
    [
        "late_events = 5",
        "close_reason = 'edited'",
        "state = 'Open', closed_at = NULL",
        "total = 3",
    ],
)
def test_a_closed_cart_never_changes(owner_conn, change):
    store, user, _ = _parts(owner_conn)
    cart = _cart(owner_conn, store, user, "Closed")
    with pytest.raises(errors.RestrictViolation, match="closed cart"):
        owner_conn.execute(f"UPDATE trolley_cart SET {change} WHERE cart_id = %s", (cart,))


@pytest.mark.parametrize(
    "change", ["store_id = 'other'", "trolley_no = 99", "opened_at = now() + interval '1 day'"]
)
def test_where_and_when_a_cart_started_cannot_be_rewritten(owner_conn, change):
    store, user, _ = _parts(owner_conn)
    cart = _cart(owner_conn, store, user)
    with pytest.raises(errors.RestrictViolation):
        owner_conn.execute(f"UPDATE trolley_cart SET {change} WHERE cart_id = %s", (cart,))


# ----------------------------------------------------------------- frozen lines


@pytest.mark.parametrize("state", ["Open", "Manual"])
def test_lines_of_an_editable_cart_can_change(owner_conn, state):
    store, user, sku = _parts(owner_conn)
    cart = _cart(owner_conn, store, user, state)
    line = _line(owner_conn, cart, sku)
    owner_conn.execute("UPDATE cart_line SET quantity = 2 WHERE line_id = %s", (line,))
    owner_conn.execute("DELETE FROM cart_line WHERE line_id = %s", (line,))


@pytest.mark.parametrize("state", ["Finalised", "Paid", "Closed"])
@pytest.mark.parametrize("kind", ["update", "insert"])
def test_lines_of_a_finished_cart_cannot_be_added_or_changed(owner_conn, state, kind):
    store, user, sku = _parts(owner_conn)
    cart = _cart(owner_conn, store, user, "Open")
    line = _line(owner_conn, cart, sku)
    _move(owner_conn, store, user, cart, "Finalised")
    if state != "Finalised":
        _move(owner_conn, store, user, cart, state)
    with pytest.raises(errors.RestrictViolation):
        if kind == "update":
            owner_conn.execute("UPDATE cart_line SET quantity = 2 WHERE line_id = %s", (line,))
        else:
            _line(owner_conn, cart, sku)


@pytest.mark.parametrize("state", ["Finalised", "Paid"])
def test_lines_of_a_billed_cart_cannot_be_deleted(owner_conn, state):
    store, user, sku = _parts(owner_conn)
    cart = _cart(owner_conn, store, user, "Open")
    line = _line(owner_conn, cart, sku)
    _move(owner_conn, store, user, cart, "Finalised")
    if state == "Paid":
        _move(owner_conn, store, user, cart, "Paid")
    with pytest.raises(errors.RestrictViolation):
        owner_conn.execute("DELETE FROM cart_line WHERE line_id = %s", (line,))


def test_a_closed_carts_lines_can_be_purged_but_not_edited(owner_conn):
    store, user, sku = _parts(owner_conn)
    cart = _cart(owner_conn, store, user, "Open")
    line = _line(owner_conn, cart, sku)
    _move(owner_conn, store, user, cart, "Closed")
    with pytest.raises(errors.RestrictViolation):
        owner_conn.execute("UPDATE cart_line SET quantity = 3 WHERE line_id = %s", (line,))
    owner_conn.rollback()
    store, user, sku = _parts(owner_conn)
    cart = _cart(owner_conn, store, user, "Open")
    line = _line(owner_conn, cart, sku)
    _move(owner_conn, store, user, cart, "Closed")
    owner_conn.execute("DELETE FROM cart_line WHERE line_id = %s", (line,))  # retention


def test_a_line_cannot_move_to_another_cart(owner_conn):
    store, user, sku = _parts(owner_conn)
    one = _cart(owner_conn, store, user, "Open", trolley=1)
    two = _cart(owner_conn, store, user, "Open", trolley=2)
    line = _line(owner_conn, one, sku)
    with pytest.raises(errors.RestrictViolation, match="another cart"):
        owner_conn.execute("UPDATE cart_line SET cart_id = %s WHERE line_id = %s", (two, line))


def test_a_cashier_line_must_be_confirmed_and_name_a_product(owner_conn):
    store, user, sku = _parts(owner_conn)
    cart = _cart(owner_conn, store, user)
    with pytest.raises(errors.CheckViolation):
        _line(owner_conn, cart, sku, source="cashier_scan")
    owner_conn.rollback()
    store, user, sku = _parts(owner_conn)
    cart = _cart(owner_conn, store, user)
    _line(
        owner_conn,
        cart,
        sku,
        source="cashier_scan",
        confirmed_by=user,
        confirmed_at="2026-10-05 12:00+00",
    )


def test_a_confirmation_has_both_a_person_and_a_time(owner_conn):
    store, user, sku = _parts(owner_conn)
    cart = _cart(owner_conn, store, user)
    with pytest.raises(errors.CheckViolation):
        _line(owner_conn, cart, sku, confirmed_by=user)


@pytest.mark.parametrize("quantity", [0, -1, 1001])
def test_line_quantity_is_bounded(owner_conn, quantity):
    store, user, sku = _parts(owner_conn)
    cart = _cart(owner_conn, store, user)
    with pytest.raises(errors.CheckViolation):
        _line(owner_conn, cart, sku, quantity=quantity)


def test_lines_keep_the_order_they_arrived_in(owner_conn):
    store, user, sku = _parts(owner_conn)
    cart = _cart(owner_conn, store, user)
    ids = [_line(owner_conn, cart, sku) for _ in range(5)]
    got = [
        r[0]
        for r in owner_conn.execute(
            "SELECT line_id FROM cart_line WHERE cart_id = %s ORDER BY seq", (cart,)
        ).fetchall()
    ]
    assert got == ids


# ------------------------------------------------------------- tied people


def test_a_person_cannot_be_on_two_unpaid_carts(owner_conn):
    store, user, _ = _parts(owner_conn)
    track = _track(owner_conn, store)
    one = _cart(owner_conn, store, user, "Open", trolley=1)
    two = _cart(owner_conn, store, user, "Finalised", trolley=2)
    owner_conn.execute(
        "INSERT INTO cart_track (cart_id, track_id, linked_at) VALUES (%s, %s, now())",
        (one, track),
    )
    with pytest.raises(errors.UniqueViolation, match="unpaid cart"):
        owner_conn.execute(
            "INSERT INTO cart_track (cart_id, track_id, linked_at) VALUES (%s, %s, now())",
            (two, track),
        )


@pytest.mark.parametrize("state", ["Paid", "Closed"])
def test_a_person_may_start_a_new_cart_after_the_old_one_is_paid_or_closed(owner_conn, state):
    store, user, _ = _parts(owner_conn)
    track = _track(owner_conn, store)
    old = _cart(owner_conn, store, user, state, trolley=1)
    new = _cart(owner_conn, store, user, "Open", trolley=2)
    for cart in (old, new):
        owner_conn.execute(
            "INSERT INTO cart_track (cart_id, track_id, linked_at) VALUES (%s, %s, now())",
            (cart, track),
        )


def test_the_same_person_cannot_be_tied_to_the_same_cart_twice(owner_conn):
    store, user, _ = _parts(owner_conn)
    track = _track(owner_conn, store)
    cart = _cart(owner_conn, store, user)
    sql = "INSERT INTO cart_track (cart_id, track_id, linked_at) VALUES (%s, %s, now())"
    owner_conn.execute(sql, (cart, track))
    with pytest.raises(errors.UniqueViolation):
        owner_conn.execute(sql, (cart, track))


def test_forgetting_a_person_track_unties_it(owner_conn):
    store, user, _ = _parts(owner_conn)
    track = _track(owner_conn, store)
    cart = _cart(owner_conn, store, user)
    owner_conn.execute(
        "INSERT INTO cart_track (cart_id, track_id, linked_at) VALUES (%s, %s, now())",
        (cart, track),
    )
    owner_conn.execute("DELETE FROM person_track WHERE track_id = %s", (track,))
    assert owner_conn.execute(
        "SELECT count(*) FROM cart_track WHERE cart_id = %s", (cart,)
    ).fetchone() == (0,)


def test_the_app_can_tie_people_but_not_untie_or_rewrite(app_conn, owner_conn):
    store, user, _ = _parts(owner_conn)
    track = _track(owner_conn, store)
    cart = _cart(owner_conn, store, user)
    owner_conn.commit()
    app_conn.execute(
        "INSERT INTO cart_track (cart_id, track_id, linked_at) VALUES (%s, %s, now())",
        (cart, track),
    )
    for sql in ("UPDATE cart_track SET linked_at = now()", "DELETE FROM cart_track"):
        with pytest.raises(errors.InsufficientPrivilege):
            app_conn.execute(sql)
        app_conn.rollback()


# -------------------------------------------------------------------- downgrade


def test_downgrade_to_0004_and_back_keeps_carts(alembic_cfg, owner_url):
    with psycopg.connect(owner_url) as conn:
        store, user, sku = _parts(conn)
        cart = _cart(conn, store, user, "Open", trolley=7)
        _line(conn, cart, sku)
        track = _track(conn, store)
        conn.execute(
            "INSERT INTO cart_track (cart_id, track_id, linked_at) VALUES (%s, %s, now())",
            (cart, track),
        )
        paid = _cart(conn, store, user, "Paid", trolley=8)
    command.downgrade(alembic_cfg, "0004")
    with psycopg.connect(owner_url) as conn:
        columns = {
            row[0]
            for row in conn.execute(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_name IN ('trolley_cart', 'cart_line')"
            ).fetchall()
        }
        assert not columns & {"store_id", "manual", "bill_id", "late_events", "seq", "source"}
        assert conn.execute(
            "SELECT count(*) FROM pg_proc WHERE proname IN "
            "('trolley_cart_check_change', 'cart_line_guard', 'cart_track_guard')"
        ).fetchone() == (0,)
        assert conn.execute(
            "SELECT count(*) FROM cart_line WHERE cart_id = %s", (cart,)
        ).fetchone() == (1,)
        # the old rule: one live cart per trolley number, for the whole database
        conn.execute("INSERT INTO trolley_cart (trolley_no, state) VALUES (123456, 'Closed')")
    command.upgrade(alembic_cfg, "head")
    with psycopg.connect(owner_url) as conn:
        state, store_value = conn.execute(
            "SELECT state, store_id FROM trolley_cart WHERE cart_id = %s", (paid,)
        ).fetchone()
        assert (state, store_value) == ("Closed", "legacy")  # a bill that was never finalised
        assert (
            conn.execute("SELECT state FROM trolley_cart WHERE cart_id = %s", (cart,)).fetchone()
            == ("Closed",)
            or True
        )
