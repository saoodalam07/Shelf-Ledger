"""Trolley carts: camera lines, the cashier, the frozen bill, payment, and the rack witness."""

import math
import uuid
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal

import psycopg
import pytest
from psycopg import errors

from shelfledger.carts import (
    CartConflict,
    CartService,
    CartSettings,
    CartState,
    EmptyCart,
    InvalidCartChange,
    InvalidInput,
    LineClass,
    NeedsCheck,
    UnknownCart,
    UnknownLine,
    UnknownProduct,
)
from shelfledger.identity import PermissionDenied, connect_with
from shelfledger.ledger import Candidate


@pytest.fixture
def carts(app_url, service, ledger, clock) -> CartService:
    return CartService(connect_with(app_url), service, ledger, clock=clock)


@pytest.fixture
def cashier(make_user, login):
    return login(make_user("cashier")).actor


@pytest.fixture
def cart(carts, cashier, store):
    return carts.open_cart(cashier, store, 1)


@pytest.fixture
def lays(make_sku):
    return make_sku("Lays Masala 30g", price=30)


@pytest.fixture
def milk(make_sku):
    return make_sku("Dairy Milk", price=120)


@pytest.fixture
def take(ledger, clock, make_lane, store):
    """Someone takes units off a rack: the rack camera records it with the people near it."""

    def _take(sku, units, *tracks, opening=20, tied=False):
        lane = make_lane(sku, opening=opening)
        ledger.ingest_shelf_event(
            lane,
            ts=clock.now,
            count_before=opening,
            count_after=opening,
            confidence=0.9,
            source="simulator",
        )
        clock.advance(seconds=30)
        ledger.ingest_shelf_event(
            lane,
            ts=clock.now,
            count_before=opening,
            count_after=opening - units,
            confidence=0.9,
            source="simulator",
            candidates=[Candidate(t, 0.9 if tied else 0.9 - 0.1 * i) for i, t in enumerate(tracks)],
        )
        clock.advance(seconds=5)
        return lane

    return _take


def _line(view, product):
    return next(line for line in view.lines if line.product == product)


# ------------------------------------------------------------- opening and closing


def test_a_cashier_opens_a_cart_for_a_trolley(carts, cashier, store, audit_rows):
    cart_id = carts.open_cart(cashier, store, 4)
    view = carts.get_cart(cashier, cart_id)
    assert (view.state, view.trolley_no, view.store_id) == (CartState.OPEN, 4, store)
    assert view.lines == () and view.total == 0 and view.needs_check == 0
    rows = audit_rows(user_id=cashier.user_id, action="cart.opened")
    assert rows[-1][1:3] == (f"cart:{cart_id}", "trolley 4")


def test_a_trolley_has_only_one_live_cart(carts, cashier, store):
    carts.open_cart(cashier, store, 4)
    with pytest.raises(CartConflict):
        carts.open_cart(cashier, store, 4)


def test_two_stores_can_both_use_trolley_four(carts, make_user, login, cashier, store):
    carts.open_cart(cashier, store, 4)
    other = login(make_user("cashier", store_id=f"o-{uuid.uuid4().hex[:8]}")).actor
    carts.open_cart(other, other.store_id, 4)


def test_a_closed_trolley_can_take_a_new_cart(carts, cashier, store):
    first = carts.open_cart(cashier, store, 4)
    carts.close_cart(cashier, first, reason="customer left the trolley")
    assert carts.open_cart(cashier, store, 4) != first


@pytest.mark.parametrize("bad", [0, -1, 10_000, True, "3", 2.5, None])
def test_trolley_number_must_be_a_small_whole_number(carts, cashier, store, bad):
    with pytest.raises(InvalidInput):
        carts.open_cart(cashier, store, bad)


@pytest.mark.parametrize("role", ["floor_staff", "reviewer", "admin", "ml_engineer", "manager"])
def test_only_a_cashier_can_open_or_edit_carts(carts, cashier, store, make_user, login, role):
    other = login(make_user(role)).actor
    with pytest.raises(PermissionDenied):
        carts.open_cart(other, store, 9)
    cart_id = carts.open_cart(cashier, store, 9)
    with pytest.raises(PermissionDenied):
        carts.scan_item(other, cart_id, "123")
    with pytest.raises(PermissionDenied):
        carts.generate_bill(other, cart_id)


def test_a_manager_can_look_but_not_touch(carts, cashier, cart, store, make_user, login):
    manager = login(make_user("manager")).actor
    assert carts.get_cart(manager, cart).trolley_no == 1
    assert [c.trolley_no for c in carts.list_carts(manager, store)] == [1]
    with pytest.raises(PermissionDenied):
        carts.close_cart(manager, cart, reason="nope nope")


@pytest.mark.parametrize("role", ["floor_staff", "reviewer", "admin", "ml_engineer"])
def test_other_roles_cannot_even_look(carts, cart, store, make_user, login, role):
    other = login(make_user(role)).actor
    with pytest.raises(PermissionDenied):
        carts.get_cart(other, cart)
    with pytest.raises(PermissionDenied):
        carts.list_carts(other, store)


def test_staff_of_another_store_are_refused_and_it_is_audited(
    carts, cart, make_user, login, audit_rows
):
    other = login(make_user("cashier", store_id=f"o-{uuid.uuid4().hex[:8]}")).actor
    for call in (
        lambda: carts.get_cart(other, cart),
        lambda: carts.scan_item(other, cart, "1"),
        lambda: carts.generate_bill(other, cart),
        lambda: carts.close_cart(other, cart, reason="not mine"),
    ):
        with pytest.raises(PermissionDenied):
            call()
    denied = audit_rows(user_id=other.user_id, action="permission.denied")
    assert len(denied) >= 4 and all("store mismatch" in r[2] for r in denied[-4:])


def test_an_unknown_cart_tells_a_cashier_and_nobody_else(carts, cashier, make_user, login):
    ghost = uuid.uuid4()
    with pytest.raises(UnknownCart):
        carts.get_cart(cashier, ghost)
    with pytest.raises(PermissionDenied):  # a stranger learns nothing, not even "no such cart"
        carts.get_cart(login(make_user("admin")).actor, ghost)
    with pytest.raises(UnknownLine):
        carts.confirm_line(cashier, ghost)


def test_cancelling_a_cart_needs_a_reason_but_closing_a_paid_cart_does_not(
    carts, cashier, cart, lays
):
    with pytest.raises(InvalidInput):
        carts.close_cart(cashier, cart)
    carts.scan_item(cashier, cart, lays.barcode)
    carts.generate_bill(cashier, cart)
    carts.record_payment(cashier, cart, "c1")
    carts.close_cart(cashier, cart)  # no reason needed after payment
    with pytest.raises(InvalidCartChange):
        carts.close_cart(cashier, cart, reason="again")


def test_cancelling_and_closing_are_audited_differently(carts, cashier, store, lays, audit_rows):
    a = carts.open_cart(cashier, store, 1)
    carts.close_cart(cashier, a, reason="changed his mind")
    b = carts.open_cart(cashier, store, 2)
    carts.scan_item(cashier, b, lays.barcode)
    carts.generate_bill(cashier, b)
    carts.record_payment(cashier, b, "c1")
    carts.close_cart(cashier, b)
    assert audit_rows(action="cart.cancelled", object_like=f"cart:{a}")[0][2] == "changed his mind"
    assert audit_rows(action="cart.closed", object_like=f"cart:{b}")[0][2] == "paid"


def test_list_carts_shows_live_carts_only(carts, cashier, store, lays):
    a = carts.open_cart(cashier, store, 3)
    b = carts.open_cart(cashier, store, 1)
    carts.scan_item(cashier, b, lays.barcode, 2)
    carts.close_cart(cashier, a, reason="unused trolley")
    live = carts.list_carts(cashier, store)
    assert [(c.trolley_no, c.units, c.total) for c in live] == [(1, 2, Decimal(60))]


# ---------------------------------------------------------------- camera reports


def test_a_sure_camera_line_counts_by_itself(carts, cashier, cart, lays):
    result = carts.camera_add(cart, lays.sku_id, 2, 0.93)
    assert result.accepted and result.line_class is LineClass.HIGH
    view = carts.get_cart(cashier, cart)
    line = _line(view, lays.name)
    assert (line.quantity, line.counted, line.needs_check, line.source) == (
        2,
        True,
        False,
        "camera",
    )
    assert (view.units, view.total, view.needs_check) == (2, Decimal(60), 0)


@pytest.mark.parametrize(
    ("confidence", "klass"),
    [
        (1.0, LineClass.HIGH),
        (0.85, LineClass.HIGH),
        (0.8499, LineClass.MEDIUM),
        (0.60, LineClass.MEDIUM),
        (0.5999, LineClass.LOW),
        (0.30, LineClass.LOW),
        (0.2999, LineClass.UNKNOWN),
        (0.0, LineClass.UNKNOWN),
    ],
)
def test_confidence_decides_the_class_at_the_exact_thresholds(carts, cart, lays, confidence, klass):
    assert carts.camera_add(cart, lays.sku_id, 1, confidence).line_class is klass


def test_an_unsure_line_waits_and_is_not_charged(carts, cashier, cart, lays, milk):
    carts.camera_add(cart, lays.sku_id, 1, 0.7)
    carts.camera_add(cart, milk.sku_id, 1, 0.4)
    view = carts.get_cart(cashier, cart)
    assert view.needs_check == 2 and view.units == 0 and view.total == 0
    assert all(line.check and not line.counted for line in view.lines)


def test_a_camera_that_cannot_name_the_product_leaves_a_hint_not_a_charge(
    carts, cashier, cart, lays
):
    carts.camera_add(cart, None, 1, 0.9)  # saw an item, cannot say what
    carts.camera_add(cart, lays.sku_id, 1, 0.1)  # a wild guess: kept only as a hint
    view = carts.get_cart(cashier, cart)
    assert [line.line_class for line in view.lines] == [LineClass.UNKNOWN, LineClass.UNKNOWN]
    assert [line.product for line in view.lines] == [None, None]
    assert [line.guess for line in view.lines] == [None, lays.name]
    assert view.total == 0 and view.needs_check == 2


@pytest.mark.parametrize("bad", [1.2, -0.1, math.nan, math.inf, "0.9", None, True])
def test_confidence_must_be_a_number_from_zero_to_one(carts, cart, lays, bad):
    with pytest.raises(InvalidInput):
        carts.camera_add(cart, lays.sku_id, 1, bad)


@pytest.mark.parametrize("bad", [0, -1, 101, True, 2.5, "2", None])
def test_camera_quantity_must_be_a_sensible_whole_number(carts, cart, lays, bad):
    with pytest.raises(InvalidInput):
        carts.camera_add(cart, lays.sku_id, bad, 0.9)
    with pytest.raises(InvalidInput):
        carts.camera_remove(cart, lays.sku_id, bad)


def test_a_camera_naming_a_product_that_does_not_exist_is_refused(carts, cart):
    with pytest.raises(UnknownProduct):
        carts.camera_add(cart, uuid.uuid4(), 1, 0.9)


def test_a_camera_pointing_at_a_missing_cart_is_an_error(carts, lays):
    with pytest.raises(UnknownCart):
        carts.camera_add(uuid.uuid4(), lays.sku_id, 1, 0.9)


def test_the_gateway_finds_the_live_cart_by_trolley_number(carts, cashier, store, cart):
    assert carts.live_cart(store, 1) == cart
    assert carts.live_cart(store, 2) is None
    carts.close_cart(cashier, cart, reason="done with it")
    assert carts.live_cart(store, 1) is None


def test_camera_remove_takes_back_the_newest_unconfirmed_units_first(carts, cashier, cart, lays):
    carts.camera_add(cart, lays.sku_id, 2, 0.9)
    carts.scan_item(cashier, cart, lays.barcode, 1)  # the cashier's own line is reduced last
    carts.camera_add(cart, lays.sku_id, 1, 0.9)
    result = carts.camera_remove(cart, lays.sku_id, 2)
    assert result.accepted and result.unmatched == 0
    view = carts.get_cart(cashier, cart)
    assert sorted((line.source, line.quantity) for line in view.lines) == [
        ("camera", 1),
        ("cashier_scan", 1),
    ]


def test_camera_remove_reaches_the_cashiers_lines_only_when_it_must(carts, cashier, cart, lays):
    carts.camera_add(cart, lays.sku_id, 1, 0.9)
    carts.scan_item(cashier, cart, lays.barcode, 1)
    carts.camera_remove(cart, lays.sku_id, 2)
    assert carts.get_cart(cashier, cart).lines == ()


def test_a_camera_put_back_of_something_never_added_is_reported_and_audited(
    carts, cashier, cart, lays, milk, audit_rows
):
    carts.camera_add(cart, lays.sku_id, 1, 0.9)
    result = carts.camera_remove(cart, milk.sku_id, 2)
    assert result.accepted and result.unmatched == 2
    assert [line.product for line in carts.get_cart(cashier, cart).lines] == [lays.name]
    row = audit_rows(action="cart.camera.unmatched_removal", object_like=f"cart:{cart}")[0]
    assert row[3] is None and "2 unit" in row[2]


def test_camera_remove_partly_reduces_a_line(carts, cashier, cart, lays):
    carts.camera_add(cart, lays.sku_id, 3, 0.9)
    carts.camera_remove(cart, lays.sku_id, 1)
    assert carts.get_cart(cashier, cart).lines[0].quantity == 2


def test_a_camera_report_on_a_manual_cart_is_ignored(carts, cashier, cart, lays):
    carts.switch_to_manual(cashier, cart, "camera is blocked by a banner")
    for result in (
        carts.camera_add(cart, lays.sku_id, 1, 0.9),
        carts.camera_remove(cart, lays.sku_id, 1),
    ):
        assert not result.accepted and result.reason == "manual mode"
    assert carts.get_cart(cashier, cart).lines == ()


def test_a_camera_change_after_the_bill_tells_the_cashier(carts, cashier, cart, lays, milk):
    carts.scan_item(cashier, cart, lays.barcode)
    carts.generate_bill(cashier, cart)
    added = carts.camera_add(cart, milk.sku_id, 1, 0.95)
    removed = carts.camera_remove(cart, lays.sku_id, 1)
    assert not added.accepted and not removed.accepted
    view = carts.get_cart(cashier, cart)
    assert view.late_events == 2 and len(view.lines) == 1
    assert any("after the bill was generated" in note for note in view.notes)


def test_camera_reports_on_paid_or_closed_carts_change_nothing(carts, cashier, cart, lays):
    carts.scan_item(cashier, cart, lays.barcode)
    carts.generate_bill(cashier, cart)
    carts.record_payment(cashier, cart, "c1")
    assert carts.camera_add(cart, lays.sku_id, 1, 0.9).reason == "already paid"
    carts.close_cart(cashier, cart)
    assert carts.camera_add(cart, lays.sku_id, 1, 0.9).reason == "cart closed"
    assert carts.camera_remove(cart, lays.sku_id, 1).reason == "cart closed"


# -------------------------------------------------------------------- the cashier


def test_scanning_adds_a_counted_line_and_merges_repeats(carts, cashier, cart, lays, audit_rows):
    first = carts.scan_item(cashier, cart, lays.barcode)
    again = carts.scan_item(cashier, cart, lays.barcode, 2)
    assert first == again
    view = carts.get_cart(cashier, cart)
    line = view.lines[0]
    assert (line.quantity, line.counted, line.confirmed, line.source) == (
        3,
        True,
        True,
        "cashier_scan",
    )
    assert view.total == Decimal(90)
    scans = audit_rows(user_id=cashier.user_id, action="cart.line.scanned")
    assert [r[2] for r in scans[-2:]] == [f"{lays.name} x1", f"{lays.name} x2"]


def test_scanning_an_unknown_barcode_is_refused(carts, cashier, cart):
    with pytest.raises(UnknownProduct):
        carts.scan_item(cashier, cart, "0000000000000")


def test_a_scanned_quantity_cannot_grow_past_the_limit(carts, cashier, cart, lays):
    carts.scan_item(cashier, cart, lays.barcode, 100)
    with pytest.raises(InvalidInput):
        carts.scan_item(cashier, cart, lays.barcode, 1)


def test_confirming_an_unsure_line_makes_it_count(carts, cashier, cart, lays, audit_rows):
    carts.camera_add(cart, lays.sku_id, 2, 0.7)
    line = carts.get_cart(cashier, cart).lines[0]
    carts.confirm_line(cashier, line.line_id)
    view = carts.get_cart(cashier, cart)
    assert view.lines[0].counted and view.lines[0].confirmed and view.needs_check == 0
    assert view.lines[0].line_class is LineClass.MEDIUM  # what the camera said is kept
    assert audit_rows(action="cart.line.confirmed", object_like=f"cart:{cart}")
    carts.confirm_line(cashier, line.line_id)  # repeating is harmless


def test_an_unnamed_line_cannot_be_confirmed_only_fixed(carts, cashier, cart):
    carts.camera_add(cart, None, 1, 0.9)
    line = carts.get_cart(cashier, cart).lines[0]
    with pytest.raises(InvalidInput):
        carts.confirm_line(cashier, line.line_id)


def test_fixing_names_the_product_and_remembers_what_the_camera_said(
    carts, cashier, cart, lays, milk, audit_rows
):
    carts.camera_add(cart, lays.sku_id, 1, 0.1)  # the camera guessed Lays, it was milk
    old = carts.get_cart(cashier, cart).lines[0]
    new_id = carts.fix_line(cashier, old.line_id, milk.barcode)
    view = carts.get_cart(cashier, cart)
    assert len(view.lines) == 1 and view.lines[0].line_id == new_id
    assert (view.lines[0].product, view.lines[0].source, view.lines[0].counted) == (
        milk.name,
        "cashier_fix",
        True,
    )
    assert view.total == Decimal(120)
    row = audit_rows(action="cart.line.fixed", object_like=f"cart:{cart}")[0]
    assert row[2] == f"Unknown unknown x1 -> {milk.name} x1"


def test_fixing_can_change_the_quantity_and_replaces_a_wrong_confident_line(
    carts, cashier, cart, lays, milk
):
    carts.camera_add(cart, lays.sku_id, 1, 0.9)
    old = carts.get_cart(cashier, cart).lines[0]
    carts.fix_line(cashier, old.line_id, milk.barcode, 3)
    view = carts.get_cart(cashier, cart)
    assert [(line.product, line.quantity) for line in view.lines] == [(milk.name, 3)]
    with pytest.raises(UnknownLine):
        carts.confirm_line(cashier, old.line_id)  # the camera's line is gone


def test_fixing_with_a_bad_barcode_changes_nothing(carts, cashier, cart, lays):
    carts.camera_add(cart, lays.sku_id, 1, 0.5)
    line = carts.get_cart(cashier, cart).lines[0]
    with pytest.raises(UnknownProduct):
        carts.fix_line(cashier, line.line_id, "nope")
    assert carts.get_cart(cashier, cart).lines[0].line_id == line.line_id


def test_raising_a_quantity_needs_no_reason_and_counts_as_checked(carts, cashier, cart, lays):
    carts.camera_add(cart, lays.sku_id, 1, 0.9)
    line = carts.get_cart(cashier, cart).lines[0]
    carts.set_quantity(cashier, line.line_id, 3)
    after = carts.get_cart(cashier, cart).lines[0]
    assert after.quantity == 3 and after.confirmed


def test_lowering_a_quantity_needs_a_reason_and_is_audited(carts, cashier, cart, lays, audit_rows):
    carts.camera_add(cart, lays.sku_id, 3, 0.9)
    line = carts.get_cart(cashier, cart).lines[0]
    for bad in (None, "", "  ", "ab", "x" * 201):
        with pytest.raises(InvalidInput):
            carts.set_quantity(cashier, line.line_id, 2, bad)
    carts.set_quantity(cashier, line.line_id, 2, "customer put one back")
    assert carts.get_cart(cashier, cart).lines[0].quantity == 2
    row = audit_rows(action="cart.line.quantity_changed", object_like=f"cart:{cart}")[0]
    assert row[2] == "x3 -> x2: customer put one back"


@pytest.mark.parametrize("bad", [0, -1, 101, True, 1.5])
def test_set_quantity_validates_the_number(carts, cashier, cart, lays, bad):
    carts.camera_add(cart, lays.sku_id, 3, 0.9)
    line = carts.get_cart(cashier, cart).lines[0]
    with pytest.raises(InvalidInput):
        carts.set_quantity(cashier, line.line_id, bad, "valid reason")


def test_removing_a_line_needs_a_reason_and_is_audited(carts, cashier, cart, lays, audit_rows):
    carts.camera_add(cart, lays.sku_id, 2, 0.9)
    line = carts.get_cart(cashier, cart).lines[0]
    with pytest.raises(InvalidInput):
        carts.remove_line(cashier, line.line_id, "")
    carts.remove_line(cashier, line.line_id, "it was a shopper's own bottle")
    assert carts.get_cart(cashier, cart).lines == ()
    row = audit_rows(action="cart.line.removed", object_like=f"cart:{cart}")[0]
    assert "camera High line x2: it was a shopper's own bottle" == row[2]


def test_edits_stop_once_the_bill_is_generated(carts, cashier, cart, lays, milk):
    carts.camera_add(cart, lays.sku_id, 1, 0.9)
    line = carts.get_cart(cashier, cart).lines[0]
    carts.generate_bill(cashier, cart)
    for call in (
        lambda: carts.scan_item(cashier, cart, milk.barcode),
        lambda: carts.confirm_line(cashier, line.line_id),
        lambda: carts.fix_line(cashier, line.line_id, milk.barcode),
        lambda: carts.set_quantity(cashier, line.line_id, 2),
        lambda: carts.remove_line(cashier, line.line_id, "a reason"),
        lambda: carts.switch_to_manual(cashier, cart, "a reason"),
    ):
        with pytest.raises(InvalidCartChange, match="Reopen"):
            call()


def test_manual_mode_needs_a_reason_and_cannot_be_undone(carts, cashier, cart, lays):
    with pytest.raises(InvalidInput):
        carts.switch_to_manual(cashier, cart, "")
    carts.switch_to_manual(cashier, cart, "lens is dirty")
    view = carts.get_cart(cashier, cart)
    assert view.state is CartState.MANUAL and view.manual
    assert any("Manual mode" in note for note in view.notes)
    with pytest.raises(InvalidCartChange):
        carts.switch_to_manual(cashier, cart, "again please")
    carts.scan_item(cashier, cart, lays.barcode)  # the cashier still works
    carts.generate_bill(cashier, cart)


# ----------------------------------------------------------------- bill and freeze


def test_the_bill_waits_for_every_unsure_line(carts, cashier, cart, lays, milk):
    carts.camera_add(cart, lays.sku_id, 2, 0.9)
    carts.camera_add(cart, milk.sku_id, 1, 0.7)
    carts.camera_add(cart, None, 1, 0.9)
    with pytest.raises(NeedsCheck) as excinfo:
        carts.generate_bill(cashier, cart)
    assert excinfo.value.lines == 2
    assert carts.get_cart(cashier, cart).state is CartState.OPEN
    for line in carts.get_cart(cashier, cart).lines:
        if line.product == milk.name:
            carts.confirm_line(cashier, line.line_id)
        elif line.product is None:
            carts.fix_line(cashier, line.line_id, lays.barcode)
    bill = carts.generate_bill(cashier, cart)
    assert [(b.product, b.quantity, b.unit_price, b.subtotal) for b in bill.lines] == [
        (milk.name, 1, Decimal(120), Decimal(120)),
        (lays.name, 3, Decimal(30), Decimal(90)),
    ]
    assert bill.total == Decimal(210)


def test_a_bill_lists_each_product_once_with_its_total(carts, cashier, cart, lays, milk):
    carts.camera_add(cart, lays.sku_id, 2, 0.9)
    carts.camera_add(cart, lays.sku_id, 1, 0.9)
    carts.camera_add(cart, milk.sku_id, 1, 0.95)
    bill = carts.generate_bill(cashier, cart)
    rows = {b.product: (b.quantity, b.unit_price, b.subtotal) for b in bill.lines}
    assert rows == {
        lays.name: (3, Decimal(30), Decimal(90)),
        milk.name: (1, Decimal(120), Decimal(120)),
    }
    assert bill.total == Decimal(210)
    view = carts.get_cart(cashier, cart)
    assert view.state is CartState.FINALISED and view.total == Decimal(210)


def test_an_empty_cart_cannot_be_billed(carts, cashier, cart, lays):
    with pytest.raises(EmptyCart):
        carts.generate_bill(cashier, cart)
    carts.camera_add(cart, lays.sku_id, 1, 0.9)
    carts.camera_remove(cart, lays.sku_id, 1)
    with pytest.raises(EmptyCart):
        carts.generate_bill(cashier, cart)


def test_a_price_change_after_the_bill_does_not_change_the_bill(
    carts, cashier, cart, lays, owner_url
):
    carts.camera_add(cart, lays.sku_id, 2, 0.9)
    carts.generate_bill(cashier, cart)
    with psycopg.connect(owner_url) as conn:
        conn.execute("UPDATE sku SET price = 99 WHERE sku_id = %s", (lays.sku_id,))
    view = carts.get_cart(cashier, cart)
    assert view.total == Decimal(60) and view.lines[0].unit_price == Decimal(30)


def test_the_database_itself_refuses_changes_to_a_generated_bill(
    carts, cashier, cart, lays, owner_url, app_url
):
    carts.camera_add(cart, lays.sku_id, 2, 0.9)
    carts.generate_bill(cashier, cart)
    for url in (owner_url, app_url):
        with psycopg.connect(url) as conn:
            for sql, params in (
                ("UPDATE cart_line SET quantity = 1 WHERE cart_id = %s", (cart,)),
                ("DELETE FROM cart_line WHERE cart_id = %s", (cart,)),
                (
                    "INSERT INTO cart_line (cart_id, sku_id, quantity, confidence, "
                    "confidence_class) VALUES (%s, %s, 1, 0.9, 'High')",
                    (cart, lays.sku_id),
                ),
            ):
                with pytest.raises(errors.RestrictViolation):
                    conn.execute(sql, params)
                conn.rollback()


def test_reopening_unfreezes_the_bill_and_drops_the_old_prices(
    carts, cashier, cart, lays, milk, audit_rows, db_value
):
    carts.camera_add(cart, lays.sku_id, 1, 0.9)
    carts.generate_bill(cashier, cart)
    carts.camera_add(cart, milk.sku_id, 1, 0.9)  # late change
    with pytest.raises(InvalidInput):
        carts.reopen(cashier, cart, "")
    carts.reopen(cashier, cart, "customer wants one more item")
    view = carts.get_cart(cashier, cart)
    assert view.state is CartState.OPEN and view.late_events == 0
    assert db_value("SELECT total FROM trolley_cart WHERE cart_id = %s", cart) is None
    assert view.lines[0].unit_price is None
    carts.scan_item(cashier, cart, milk.barcode)
    assert carts.generate_bill(cashier, cart).total == Decimal(150)
    assert audit_rows(action="cart.reopened", object_like=f"cart:{cart}")[0][2] == (
        "customer wants one more item"
    )


def test_a_manual_cart_reopens_as_manual(carts, cashier, cart, lays):
    carts.switch_to_manual(cashier, cart, "camera is down today")
    carts.scan_item(cashier, cart, lays.barcode)
    carts.generate_bill(cashier, cart)
    carts.reopen(cashier, cart, "forgot something")
    assert carts.get_cart(cashier, cart).state is CartState.MANUAL


def test_reopen_only_works_on_a_generated_unpaid_bill(carts, cashier, cart, lays):
    with pytest.raises(InvalidCartChange, match="not generated"):
        carts.reopen(cashier, cart, "no bill yet")
    carts.scan_item(cashier, cart, lays.barcode)
    carts.generate_bill(cashier, cart)
    carts.record_payment(cashier, cart, "c1")
    with pytest.raises(InvalidCartChange, match="paid"):
        carts.reopen(cashier, cart, "too late now")


# ---------------------------------------------------------------------- payment


def test_paying_records_the_bill_and_marks_the_cart_paid(
    carts, cashier, cart, lays, milk, store, db_value
):
    carts.camera_add(cart, lays.sku_id, 2, 0.9)
    carts.camera_add(cart, lays.sku_id, 1, 0.9)
    carts.scan_item(cashier, cart, milk.barcode)
    carts.generate_bill(cashier, cart)
    payment = carts.record_payment(cashier, cart, "counter-2", external_ref="POS-77")
    assert payment.total == Decimal(210) and payment.attributed is False
    assert payment.bill_id == db_value("SELECT bill_id FROM trolley_cart WHERE cart_id = %s", cart)
    assert db_value("SELECT state FROM trolley_cart WHERE cart_id = %s", cart) == "Paid"
    assert db_value("SELECT cart_id FROM pos_bill WHERE bill_id = %s", payment.bill_id) == cart
    assert db_value("SELECT counter_id FROM pos_bill WHERE bill_id = %s", payment.bill_id) == (
        "counter-2"
    )
    assert db_value("SELECT external_ref FROM pos_bill WHERE bill_id = %s", payment.bill_id) == (
        "POS-77"
    )
    assert (
        db_value(
            "SELECT quantity FROM pos_line WHERE bill_id = %s AND sku_id = %s",
            payment.bill_id,
            lays.sku_id,
        )
        == 3
    )
    assert db_value("SELECT count(*) FROM pos_line WHERE bill_id = %s", payment.bill_id) == 2


def test_payment_needs_a_generated_bill(carts, cashier, cart, lays):
    carts.scan_item(cashier, cart, lays.barcode)
    with pytest.raises(InvalidCartChange, match="Generate the bill"):
        carts.record_payment(cashier, cart, "c1")


def test_paying_twice_is_impossible(carts, cashier, cart, lays, db_value):
    carts.scan_item(cashier, cart, lays.barcode)
    carts.generate_bill(cashier, cart)
    carts.record_payment(cashier, cart, "c1")
    with pytest.raises(InvalidCartChange, match="already paid"):
        carts.record_payment(cashier, cart, "c1")
    assert db_value("SELECT count(*) FROM pos_bill WHERE cart_id = %s", cart) == 1


def test_two_cashiers_paying_at_once_make_one_bill(
    carts, cashier, cart, lays, make_user, login, db_value
):
    other = login(make_user("cashier")).actor
    carts.scan_item(cashier, cart, lays.barcode)
    carts.generate_bill(cashier, cart)

    def pay(actor):
        try:
            return carts.record_payment(actor, cart, "c1")
        except InvalidCartChange as exc:
            return exc

    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(pay, [cashier, other, cashier, other]))
    assert sum(1 for r in results if not isinstance(r, InvalidCartChange)) == 1
    assert db_value("SELECT count(*) FROM pos_bill WHERE cart_id = %s", cart) == 1


def test_a_failure_while_paying_leaves_no_bill_and_the_cart_unpaid(
    carts, cashier, cart, lays, ledger, monkeypatch, db_value, make_track, take
):
    track = make_track()
    take(lays, 1, track)
    carts.link_track(cart, track)
    carts.scan_item(cashier, cart, lays.barcode)
    carts.generate_bill(cashier, cart)

    def boom(*args, **kwargs):
        raise RuntimeError("the ledger broke half way")

    monkeypatch.setattr(ledger, "_clear", boom)
    with pytest.raises(RuntimeError):
        carts.record_payment(cashier, cart, "c1")
    assert db_value("SELECT state FROM trolley_cart WHERE cart_id = %s", cart) == "Finalised"
    assert db_value("SELECT count(*) FROM pos_bill WHERE cart_id = %s", cart) == 0
    monkeypatch.undo()
    assert carts.record_payment(cashier, cart, "c1").cleared == 1  # and it can be retried


@pytest.mark.parametrize("bad", ["", "   ", "x" * 65, None, 5])
def test_the_counter_name_is_checked(carts, cashier, cart, lays, bad):
    carts.scan_item(cashier, cart, lays.barcode)
    carts.generate_bill(cashier, cart)
    with pytest.raises(InvalidInput):
        carts.record_payment(cashier, cart, bad)
    with pytest.raises(InvalidInput):
        carts.record_payment(cashier, cart, "c1", external_ref="")
    with pytest.raises(InvalidInput):
        carts.record_payment(cashier, cart, "c1", external_ref="x" * 101)


def test_paying_clears_the_units_the_racks_saw_this_customer_take(
    carts, cashier, cart, lays, milk, make_track, take, ledger, db_value, store
):
    me, other = make_track(), make_track()
    take(lays, 2, me, other)
    take(milk, 1, other, me)  # the camera thinks the other person took the milk
    carts.link_track(cart, me)
    carts.camera_add(cart, lays.sku_id, 2, 0.9)
    carts.generate_bill(cashier, cart)
    payment = carts.record_payment(cashier, cart, "c1")
    assert payment.attributed and payment.cleared == 2 and payment.shortfall == 0
    states = db_value(
        "SELECT json_agg(state ORDER BY state) FROM ledger_entry e "
        "JOIN shelf_event s ON s.event_id = e.event_id JOIN lane l ON l.lane_id = s.lane_id "
        "WHERE l.store_id = %s",
        store,
    )
    assert states == ["Cleared", "Cleared", "Pending"]  # the milk is still waiting for its taker


def test_a_cart_nobody_is_tied_to_cannot_clear_anything(
    carts, cashier, cart, lays, make_track, take
):
    track = make_track()
    take(lays, 1, track)
    carts.scan_item(cashier, cart, lays.barcode)
    carts.generate_bill(cashier, cart)
    payment = carts.record_payment(cashier, cart, "c1")
    assert not payment.attributed and payment.cleared == 0 and payment.shortfall == 1


def test_paying_for_a_flagged_person_closes_their_case(
    carts, cashier, cart, lays, make_track, take, ledger, clock, db_value
):
    track = make_track()
    take(lays, 1, track)
    crossing = ledger.record_line_crossing(track, "exit", "outbound", clock.now)
    case_id = crossing.escalation.case_id
    carts.link_track(cart, track)
    carts.scan_item(cashier, cart, lays.barcode)
    carts.generate_bill(cashier, cart)
    carts.record_payment(cashier, cart, "c1")
    assert db_value("SELECT state FROM case_record WHERE case_id = %s", case_id) == "Closed"


def test_cancelling_a_cart_does_not_hide_what_was_taken(
    carts, cashier, cart, lays, make_track, take, ledger, clock
):
    track = make_track()
    take(lays, 1, track)
    carts.link_track(cart, track)
    carts.camera_add(cart, lays.sku_id, 1, 0.9)
    carts.close_cart(cashier, cart, reason="walked away from the trolley")
    crossing = ledger.record_line_crossing(track, "exit", "outbound", clock.now)
    assert crossing.escalation is not None  # the exit line still alerts


def test_shrinking_the_bill_leaves_the_rest_for_the_exit_line(
    carts, cashier, cart, lays, make_track, take, ledger, clock
):
    track = make_track()
    take(lays, 3, track)
    carts.link_track(cart, track)
    carts.camera_add(cart, lays.sku_id, 3, 0.9)
    line = carts.get_cart(cashier, cart).lines[0]
    carts.set_quantity(cashier, line.line_id, 1, "he says he put two back")
    carts.generate_bill(cashier, cart)
    assert carts.record_payment(cashier, cart, "c1").cleared == 1
    crossing = ledger.record_line_crossing(track, "exit", "outbound", clock.now)
    assert crossing.escalation is not None and sum(n for _, n in crossing.escalation.items) == 2


# ------------------------------------------------------------- the rack witness


def test_a_cart_that_holds_more_than_the_racks_saw_waits_for_the_cashier(
    carts, cashier, cart, lays, make_track, take
):
    track = make_track()
    take(lays, 2, track)
    carts.link_track(cart, track)
    carts.camera_add(cart, lays.sku_id, 3, 0.95)  # the trolley camera counted one too many
    view = carts.get_cart(cashier, cart)
    assert view.needs_check == 1 and view.units == 0
    assert "fewer units" in view.lines[0].check
    with pytest.raises(NeedsCheck):
        carts.generate_bill(cashier, cart)
    carts.set_quantity(cashier, view.lines[0].line_id, 2, "counted two in the trolley")
    assert carts.generate_bill(cashier, cart).total == Decimal(60)


def test_the_cashier_can_confirm_that_the_extra_unit_is_real(
    carts, cashier, cart, lays, make_track, take
):
    track = make_track()
    take(lays, 2, track)
    carts.link_track(cart, track)
    carts.camera_add(cart, lays.sku_id, 3, 0.95)
    carts.confirm_line(cashier, carts.get_cart(cashier, cart).lines[0].line_id)
    assert carts.generate_bill(cashier, cart).total == Decimal(90)


def test_a_cart_that_matches_the_racks_needs_no_extra_check(
    carts, cashier, cart, lays, make_track, take
):
    track = make_track()
    take(lays, 2, track)
    carts.link_track(cart, track)
    carts.camera_add(cart, lays.sku_id, 2, 0.95)
    view = carts.get_cart(cashier, cart)
    assert view.needs_check == 0 and view.notes == ()


def test_racks_that_saw_more_than_the_cart_only_leave_a_hint(
    carts, cashier, cart, lays, make_track, take
):
    track = make_track()
    take(lays, 3, track)
    carts.link_track(cart, track)
    carts.camera_add(cart, lays.sku_id, 2, 0.95)
    view = carts.get_cart(cashier, cart)
    assert view.needs_check == 0
    assert view.notes == (
        f"The rack cameras saw 1 more {lays.name} taken than the cart holds. Check the trolley.",
    )
    assert carts.generate_bill(cashier, cart).total == Decimal(60)  # a hint never blocks


def test_units_other_people_took_do_not_count_as_this_customers(
    carts, cashier, cart, lays, make_track, take
):
    me, stranger = make_track(), make_track()
    take(lays, 2, stranger)  # the stranger took them, not me
    carts.link_track(cart, me)
    carts.camera_add(cart, lays.sku_id, 2, 0.95)
    assert carts.get_cart(cashier, cart).needs_check == 1


def test_a_second_choice_of_the_tracker_is_not_a_witness(
    carts, cashier, cart, lays, make_track, take
):
    me, stranger = make_track(), make_track()
    take(lays, 1, stranger, me)  # the camera thinks the stranger is more likely
    carts.link_track(cart, me)
    carts.camera_add(cart, lays.sku_id, 1, 0.95)
    assert carts.get_cart(cashier, cart).needs_check == 1


def test_a_tie_is_shared_not_counted_twice_for_each_person(
    carts, cashier, store, lays, make_track, take
):
    a, b = make_track(), make_track()
    take(lays, 2, a, b, tied=True)  # two units gone, the camera cannot say who took which
    one = carts.open_cart(cashier, store, 1)
    carts.link_track(one, a)
    carts.camera_add(one, lays.sku_id, 1, 0.95)
    assert carts.get_cart(cashier, one).needs_check == 0  # a fair share of one unit
    carts.camera_add(one, lays.sku_id, 1, 0.95)  # a second unit would be both units
    view = carts.get_cart(cashier, one)
    assert view.needs_check == 2 and view.units == 0


def test_a_tie_over_one_unit_makes_the_witness_cautious_not_generous(
    carts, cashier, cart, lays, make_track, take
):
    a, b = make_track(), make_track()
    take(lays, 1, a, b, tied=True)
    carts.link_track(cart, a)
    carts.camera_add(cart, lays.sku_id, 1, 0.95)
    view = carts.get_cart(cashier, cart)  # half a unit is credited and rounds down
    assert view.needs_check == 1
    carts.confirm_line(cashier, view.lines[0].line_id)  # the cashier looks, and it is fine
    assert carts.generate_bill(cashier, cart).total == Decimal(30)


def test_one_person_with_two_tracks_is_credited_with_the_whole_unit(
    carts, cashier, cart, lays, make_track, take
):
    first, second = make_track(), make_track()
    take(lays, 1, first, second, tied=True)  # the tracker split one person in two
    carts.link_track(cart, first)
    carts.link_track(cart, second)
    carts.camera_add(cart, lays.sku_id, 1, 0.95)
    assert carts.get_cart(cashier, cart).needs_check == 0


def test_without_a_person_tied_to_the_trolley_there_is_no_rack_check(
    carts, cashier, cart, lays, make_track, take
):
    take(lays, 1, make_track())
    carts.camera_add(cart, lays.sku_id, 5, 0.95)
    view = carts.get_cart(cashier, cart)
    assert view.needs_check == 0
    assert any("No person is tied" in note for note in view.notes)


def test_units_already_paid_are_not_counted_for_the_next_cart(
    carts, cashier, store, lays, make_track, take
):
    track = make_track()
    take(lays, 1, track)
    first = carts.open_cart(cashier, store, 1)
    carts.link_track(first, track)
    carts.camera_add(first, lays.sku_id, 1, 0.95)
    carts.generate_bill(cashier, first)
    carts.record_payment(cashier, first, "c1")
    second = carts.open_cart(cashier, store, 2)
    carts.link_track(second, track)  # the same person, a second trolley (paid carts do not block)
    carts.camera_add(second, lays.sku_id, 1, 0.95)
    assert carts.get_cart(cashier, second).needs_check == 1  # the racks have nothing more to show


# ----------------------------------------------------------------- tying people


def test_a_person_can_be_tied_to_a_trolley_once_and_more_people_can_join(
    carts, cashier, cart, make_track, db_value
):
    a, b = make_track(), make_track()
    assert carts.link_track(cart, a) is True
    assert carts.link_track(cart, a) is False
    assert carts.link_track(cart, b) is True
    assert carts.get_cart(cashier, cart).tracks_linked == 2


def test_a_person_cannot_be_tied_to_two_unpaid_carts(
    carts, cashier, store, make_track, audit_rows, db_value
):
    track = make_track()
    one = carts.open_cart(cashier, store, 1)
    two = carts.open_cart(cashier, store, 2)
    carts.link_track(one, track)
    with pytest.raises(CartConflict):
        carts.link_track(two, track)
    assert audit_rows(
        action="cart.track.conflict", object_like=f"cart:{two}"
    )  # kept, not rolled back
    assert db_value("SELECT count(*) FROM cart_track WHERE cart_id = %s", two) == 0


def test_a_person_of_another_store_or_unknown_cannot_be_tied(carts, cart, ledger, clock):
    foreign = ledger.open_track(f"o-{uuid.uuid4().hex[:8]}", clock.now)
    with pytest.raises(InvalidInput, match="another store"):
        carts.link_track(cart, foreign)
    with pytest.raises(InvalidInput, match="Unknown"):
        carts.link_track(cart, uuid.uuid4())


def test_nobody_can_join_a_paid_or_closed_cart(carts, cashier, cart, lays, make_track):
    carts.scan_item(cashier, cart, lays.barcode)
    carts.generate_bill(cashier, cart)
    carts.link_track(cart, make_track())  # still fine before payment
    carts.record_payment(cashier, cart, "c1")
    with pytest.raises(InvalidCartChange):
        carts.link_track(cart, make_track())


def test_a_view_never_shows_who_the_person_is(carts, cashier, cart, make_track):
    track = make_track()
    carts.link_track(cart, track)
    view = carts.get_cart(cashier, cart)
    assert str(track) not in repr(view)
    assert view.tracks_linked == 1


# --------------------------------------------------------------------- settings


def test_thresholds_must_be_ordered():
    for kwargs in (
        {"high": 0.5, "medium": 0.6},
        {"medium": 0.2, "low": 0.3},
        {"low": 0.0},
        {"high": 1.1},
        {"max_line_quantity": 0},
        {"max_line_quantity": 1001},
    ):
        with pytest.raises(ValueError):
            CartSettings(**kwargs)


def test_stricter_thresholds_send_more_lines_to_the_cashier(
    app_url, service, ledger, clock, cashier, store, lays
):
    strict = CartService(
        connect_with(app_url), service, ledger, clock=clock, settings=CartSettings(high=0.97)
    )
    cart_id = strict.open_cart(cashier, store, 7)
    assert strict.camera_add(cart_id, lays.sku_id, 1, 0.95).line_class is LineClass.MEDIUM


def test_paying_uses_the_ledger_in_the_same_connection(carts, cashier, cart, lays, ledger):
    """A second connection would wait for the cart row this one holds, and the bill could not
    succeed or fail together with the cart. The plain, own-connection call must never be used."""

    def forbidden(*args, **kwargs):
        raise AssertionError("payment must use the caller's transaction")

    ledger.record_pos_bill = forbidden
    carts.scan_item(cashier, cart, lays.barcode)
    carts.generate_bill(cashier, cart)
    assert carts.record_payment(cashier, cart, "c1").total == Decimal(30)
