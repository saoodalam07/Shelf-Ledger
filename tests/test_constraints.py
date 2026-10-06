"""Schema constraints: invalid states are rejected, and privacy rules hold."""

import pytest
from psycopg import errors

LEDGER_STATES = ["Pending", "Cleared", "Returned", "Misplaced", "OpenCase"]


def _sku(conn, barcode="8964000000001"):
    return conn.execute(
        "INSERT INTO sku (barcode, name, price) "
        "VALUES (%s, 'Lays Masala 30g', 30) RETURNING sku_id",
        (barcode,),
    ).fetchone()[0]


def _event(conn):
    sku_id = _sku(conn)
    lane_id = conn.execute(
        "INSERT INTO lane (store_id, rack_id, sku_id, opening_stock) "
        "VALUES ('s1', 'R4', %s, 10) RETURNING lane_id",
        (sku_id,),
    ).fetchone()[0]
    return conn.execute(
        "INSERT INTO shelf_event (lane_id, ts, count_before, count_after, confidence, source) "
        "VALUES (%s, now(), 10, 9, 0.9, 'camera') RETURNING event_id",
        (lane_id,),
    ).fetchone()[0]


def _entry(conn):
    return conn.execute(
        "INSERT INTO ledger_entry (event_id) VALUES (%s) RETURNING entry_id", (_event(conn),)
    ).fetchone()[0]


def _user(conn):
    return conn.execute(
        "INSERT INTO user_account (username, role, store_id, password_hash) "
        "VALUES ('mgr1', 'manager', 's1', 'x') RETURNING user_id"
    ).fetchone()[0]


# ---------------------------------------------------------------- ledger_entry


def test_ledger_entry_rejects_invalid_state(owner_conn):
    event_id = _event(owner_conn)
    with pytest.raises(errors.CheckViolation):
        owner_conn.execute(
            "INSERT INTO ledger_entry (event_id, state) VALUES (%s, 'Bogus')", (event_id,)
        )


@pytest.mark.parametrize("state", LEDGER_STATES)
def test_ledger_entry_accepts_valid_states(owner_conn, state):
    event_id = _event(owner_conn)
    # a finished entry has a finish time and a misplaced one says where it was found
    finished = "now()" if state in ("Cleared", "Returned") else "NULL"
    lane_id = (
        owner_conn.execute("SELECT lane_id FROM lane LIMIT 1").fetchone()[0]
        if state == "Misplaced"
        else None
    )
    owner_conn.execute(
        f"INSERT INTO ledger_entry (event_id, state, resolved_at, misplaced_lane_id) "
        f"VALUES (%s, %s, {finished}, %s)",
        (event_id, state, lane_id),
    )


def test_ledger_entry_defaults_to_pending(owner_conn):
    entry_id = _entry(owner_conn)
    state = owner_conn.execute(
        "SELECT state FROM ledger_entry WHERE entry_id = %s", (entry_id,)
    ).fetchone()[0]
    assert state == "Pending"


def test_one_ledger_entry_per_event(owner_conn):
    event_id = _event(owner_conn)
    owner_conn.execute("INSERT INTO ledger_entry (event_id) VALUES (%s)", (event_id,))
    with pytest.raises(errors.UniqueViolation):
        owner_conn.execute("INSERT INTO ledger_entry (event_id) VALUES (%s)", (event_id,))


# ----------------------------------------------------------------- case_record


def test_case_rejects_invalid_state(owner_conn):
    entry_id = _entry(owner_conn)
    with pytest.raises(errors.CheckViolation):
        owner_conn.execute(
            "INSERT INTO case_record (entry_id, state, reason, store_id, source) "
            "VALUES (%s, 'Guilty', 'x', 's', 'sweep')",
            (entry_id,),
        )


@pytest.mark.parametrize("state", ["Confirmed", "Dismissed"])
def test_case_decision_required_to_confirm_or_dismiss(owner_conn, state):
    entry_id = _entry(owner_conn)
    with pytest.raises(errors.CheckViolation):
        owner_conn.execute(
            "INSERT INTO case_record (entry_id, state, reason, store_id, source) "
            "VALUES (%s, %s, 'review needed', 's', 'sweep')",
            (entry_id, state),
        )


def test_case_confirmed_with_decision_is_accepted(owner_conn):
    entry_id = _entry(owner_conn)
    user_id = _user(owner_conn)
    owner_conn.execute(
        "INSERT INTO case_record (entry_id, state, reason, decision, decided_by, store_id, "
        "source, outcome, closed_at) VALUES (%s, 'Confirmed', 'review needed', "
        "'upheld after clip review', %s, 's', 'sweep', 'loss_confirmed', now())",
        (entry_id, user_id),
    )


# ---------------------------------------------------------------- trolley_cart


def test_only_one_live_cart_per_trolley(owner_conn):
    owner_conn.execute("INSERT INTO trolley_cart (store_id, trolley_no) VALUES ('s', 1)")
    with pytest.raises(errors.UniqueViolation):
        owner_conn.execute("INSERT INTO trolley_cart (store_id, trolley_no) VALUES ('s', 1)")


def test_trolley_can_be_reused_after_cart_closed(owner_conn):
    owner_conn.execute(
        "INSERT INTO trolley_cart (store_id, trolley_no, state, closed_at, close_reason) "
        "VALUES ('s', 1, 'Closed', now(), 'test')"
    )
    owner_conn.execute("INSERT INTO trolley_cart (store_id, trolley_no) VALUES ('s', 1)")


def test_cart_line_rejects_invalid_class(owner_conn):
    cart_id = owner_conn.execute(
        "INSERT INTO trolley_cart (store_id, trolley_no) VALUES ('s', 2) RETURNING cart_id"
    ).fetchone()[0]
    sku_id = _sku(owner_conn)
    with pytest.raises(errors.CheckViolation):
        owner_conn.execute(
            "INSERT INTO cart_line (cart_id, sku_id, quantity, confidence, confidence_class) "
            "VALUES (%s, %s, 1, 0.9, 'Certain')",
            (cart_id, sku_id),
        )


def _cart(conn, trolley_no):
    return conn.execute(
        "INSERT INTO trolley_cart (store_id, trolley_no) VALUES ('s', %s) RETURNING cart_id",
        (trolley_no,),
    ).fetchone()[0]


def test_cart_line_unknown_class_is_accepted_without_sku(owner_conn):
    cart_id = _cart(owner_conn, 3)
    owner_conn.execute(
        "INSERT INTO cart_line (cart_id, quantity, confidence, confidence_class) "
        "VALUES (%s, 1, 0.2, 'Unknown')",
        (cart_id,),
    )


def test_cart_line_known_class_requires_a_sku(owner_conn):
    cart_id = _cart(owner_conn, 3)
    with pytest.raises(errors.CheckViolation):
        owner_conn.execute(
            "INSERT INTO cart_line (cart_id, quantity, confidence, confidence_class) "
            "VALUES (%s, 1, 0.9, 'High')",
            (cart_id,),
        )


def test_cart_line_unknown_class_cannot_carry_a_sku(owner_conn):
    cart_id = _cart(owner_conn, 3)
    sku_id = _sku(owner_conn)
    with pytest.raises(errors.CheckViolation):
        owner_conn.execute(
            "INSERT INTO cart_line (cart_id, sku_id, quantity, confidence, confidence_class) "
            "VALUES (%s, %s, 1, 0.2, 'Unknown')",
            (cart_id, sku_id),
        )


def test_cart_line_confidence_must_be_between_zero_and_one(owner_conn):
    cart_id = owner_conn.execute(
        "INSERT INTO trolley_cart (store_id, trolley_no) VALUES ('s', 4) RETURNING cart_id"
    ).fetchone()[0]
    sku_id = _sku(owner_conn)
    with pytest.raises(errors.CheckViolation):
        owner_conn.execute(
            "INSERT INTO cart_line (cart_id, sku_id, quantity, confidence, confidence_class) "
            "VALUES (%s, %s, 1, 1.5, 'High')",
            (cart_id, sku_id),
        )


def test_negative_price_rejected(owner_conn):
    with pytest.raises(errors.CheckViolation):
        owner_conn.execute("INSERT INTO sku (barcode, name, price) VALUES ('1', 'x', -1)")


# --------------------------------------------------------------------- privacy


def _columns(conn, table):
    rows = conn.execute(
        "SELECT column_name FROM information_schema.columns "
        "WHERE table_schema = 'public' AND table_name = %s",
        (table,),
    ).fetchall()
    return {r[0] for r in rows}


def test_person_track_is_anonymous(owner_conn):
    assert _columns(owner_conn, "person_track") == {
        "track_id",
        "store_id",
        "first_seen",
        "last_seen",
        "group_id",
    }


def test_no_table_stores_card_data(owner_conn):
    rows = owner_conn.execute(
        "SELECT table_name, column_name FROM information_schema.columns "
        "WHERE table_schema = 'public' AND (column_name ILIKE '%card%' "
        "OR column_name ILIKE '%cvv%' OR column_name ILIKE '%pan%' "
        "OR column_name ILIKE '%iban%')"
    ).fetchall()
    assert rows == []


def test_no_biometric_columns(owner_conn):
    rows = owner_conn.execute(
        "SELECT table_name, column_name FROM information_schema.columns "
        "WHERE table_schema = 'public' AND (column_name ILIKE '%face%' "
        "OR column_name ILIKE '%biometric%' OR column_name ILIKE '%embedding%')"
    ).fetchall()
    assert rows == []
