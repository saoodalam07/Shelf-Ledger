"""Stock movements, stock levels and the rules around them."""

import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta

import pytest

from shelfledger.identity import PermissionDenied
from shelfledger.ledger import Candidate, InsufficientStock, InvalidEvent, UnknownReference


@pytest.fixture
def manager(make_user, login):
    return login(make_user("manager")).actor


@pytest.fixture
def floor(make_user, login):
    return login(make_user("floor_staff")).actor


@pytest.fixture
def lays(make_sku):
    return make_sku("Lays Masala 30g")


@pytest.fixture
def lane(make_lane, lays):
    return make_lane(lays, opening=0)


def _count(db_value, store, kind=None):
    sql = "SELECT count(*) FROM stock_movement WHERE store_id = %s"
    params = [store]
    if kind:
        sql += " AND kind = %s"
        params.append(kind)
    return db_value(sql, *params)


# ----------------------------------------------------------- the 1000 example


def test_example_1000_in_godown_100_on_rack_30_sold(
    ledger, manager, lays, lane, store, clock, make_track
):
    track = make_track()
    ledger.receive_stock(manager, store_id=store, sku_id=lays.sku_id, quantity=1000)
    ledger.restock_lane(manager, lane, 100)
    clock.advance(seconds=1)
    ledger.ingest_shelf_event(  # the camera sees the rack filled
        lane, ts=clock.now, count_before=0, count_after=100, confidence=0.99, source="simulator"
    )
    clock.advance(seconds=1)
    ledger.ingest_shelf_event(  # 30 units leave the rack
        lane,
        ts=clock.now,
        count_before=100,
        count_after=70,
        confidence=0.95,
        source="simulator",
        candidates=[Candidate(track, 0.9)],
    )
    before_bill = ledger.stock_levels(store, lays.sku_id)
    assert (before_bill.godown, before_bill.shelf_expected) == (900, 100)
    assert before_bill.shelf_observed == 70 and before_bill.gap == 30  # picked, not billed yet

    bill = ledger.record_pos_bill(
        store_id=store,
        counter_id="c1",
        billed_at=clock.now,
        lines=[(lays.sku_id, 30)],
        track_ids=[track],
    )
    after_bill = ledger.stock_levels(store, lays.sku_id)
    assert bill.cleared == 30 and bill.shortfall == 0
    assert after_bill.godown == 900
    assert after_bill.shelf_expected == 70
    assert after_bill.shelf_observed == 70
    assert after_bill.gap == 0
    assert after_bill.total_expected == 970


# ------------------------------------------------------------------ permissions


def test_manager_receives_stock_and_it_is_audited(
    ledger, manager, lays, store, audit_rows, db_value
):
    movement_id = ledger.receive_stock(
        manager, store_id=store, sku_id=lays.sku_id, quantity=50, note="PO 17"
    )
    row = db_value("SELECT created_by FROM stock_movement WHERE movement_id = %s", movement_id)
    assert row == manager.user_id
    audit = audit_rows(user_id=manager.user_id, action="stock.receive")
    assert audit[0][2] == "receive 50"


@pytest.mark.parametrize("role", ["cashier", "reviewer", "admin", "ml_engineer", "floor_staff"])
def test_only_a_manager_can_receive_stock(ledger, make_user, login, lays, store, role, db_value):
    actor = login(make_user(role)).actor
    with pytest.raises(PermissionDenied):
        ledger.receive_stock(actor, store_id=store, sku_id=lays.sku_id, quantity=5)
    assert _count(db_value, store) == 0


@pytest.mark.parametrize("role", ["cashier", "reviewer", "admin", "ml_engineer"])
def test_only_floor_staff_and_managers_restock(
    ledger, manager, make_user, login, lays, lane, store, role, db_value
):
    ledger.receive_stock(manager, store_id=store, sku_id=lays.sku_id, quantity=10)
    actor = login(make_user(role)).actor
    with pytest.raises(PermissionDenied):
        ledger.restock_lane(actor, lane, 5)
    assert _count(db_value, store, "restock") == 0


def test_floor_staff_can_restock_but_not_write_off(ledger, manager, floor, lays, lane, store):
    ledger.receive_stock(manager, store_id=store, sku_id=lays.sku_id, quantity=10)
    ledger.restock_lane(floor, lane, 5)
    with pytest.raises(PermissionDenied):
        ledger.write_off(floor, store_id=store, sku_id=lays.sku_id, quantity=1, note="torn")
    with pytest.raises(PermissionDenied):
        ledger.write_off(
            floor, store_id=store, sku_id=lays.sku_id, quantity=1, note="torn", lane_id=lane
        )


def test_staff_of_another_store_are_refused(ledger, make_user, login, lays, lane, store):
    outsider = login(make_user("manager", store_id="another-store")).actor
    with pytest.raises(PermissionDenied):
        ledger.receive_stock(outsider, store_id=store, sku_id=lays.sku_id, quantity=5)
    with pytest.raises(PermissionDenied):
        ledger.restock_lane(outsider, lane, 5)


def test_refusal_is_audited(ledger, make_user, login, lays, store, audit_rows):
    cashier = login(make_user("cashier")).actor
    with pytest.raises(PermissionDenied):
        ledger.receive_stock(cashier, store_id=store, sku_id=lays.sku_id, quantity=5)
    denied = audit_rows(user_id=cashier.user_id, action="permission.denied")
    assert len(denied) == 1 and "stock.receive" in denied[0][2]


# ---------------------------------------------------------------- moving stock


def test_restock_cannot_take_more_than_the_godown_holds(
    ledger, manager, lays, lane, store, db_value
):
    ledger.receive_stock(manager, store_id=store, sku_id=lays.sku_id, quantity=10)
    ledger.restock_lane(manager, lane, 10)
    with pytest.raises(InsufficientStock, match="holds only 0"):
        ledger.restock_lane(manager, lane, 1)
    assert _count(db_value, store, "restock") == 1


def test_two_restocks_at_once_cannot_overdraw_the_godown(ledger, manager, lays, lane, store):
    ledger.receive_stock(manager, store_id=store, sku_id=lays.sku_id, quantity=100)

    def attempt(_):
        try:
            ledger.restock_lane(manager, lane, 60)
        except InsufficientStock:
            return "refused"
        return "done"

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = sorted(pool.map(attempt, range(2)))
    assert outcomes == ["done", "refused"]
    assert ledger.stock_levels(store, lays.sku_id).godown == 40


def test_pull_back_moves_units_to_the_godown_and_is_limited_by_the_camera_count(
    ledger, manager, lays, lane, store, clock
):
    ledger.receive_stock(manager, store_id=store, sku_id=lays.sku_id, quantity=20)
    ledger.restock_lane(manager, lane, 20)
    clock.advance(seconds=1)
    ledger.ingest_shelf_event(
        lane, ts=clock.now, count_before=0, count_after=20, confidence=1, source="simulator"
    )
    with pytest.raises(InsufficientStock, match="holds only 20"):
        ledger.pull_back(manager, lane, 21)
    ledger.pull_back(manager, lane, 5)
    levels = ledger.stock_levels(store, lays.sku_id)
    assert (levels.godown, levels.shelf_expected) == (5, 15)


def test_pull_back_without_a_camera_count_is_allowed(ledger, manager, lays, lane, store):
    ledger.receive_stock(manager, store_id=store, sku_id=lays.sku_id, quantity=5)
    ledger.restock_lane(manager, lane, 5)
    ledger.pull_back(manager, lane, 5)
    assert ledger.stock_levels(store, lays.sku_id).godown == 5


def test_write_off_from_the_godown_needs_a_reason_and_enough_stock(
    ledger, manager, lays, lane, store, db_value
):
    ledger.receive_stock(manager, store_id=store, sku_id=lays.sku_id, quantity=10)
    for note in (None, "", "  "):
        with pytest.raises(InvalidEvent, match="reason"):
            ledger.write_off(manager, store_id=store, sku_id=lays.sku_id, quantity=1, note=note)
    with pytest.raises(InsufficientStock):
        ledger.write_off(manager, store_id=store, sku_id=lays.sku_id, quantity=11, note="rats")
    movement_id = ledger.write_off(
        manager, store_id=store, sku_id=lays.sku_id, quantity=4, note="expired batch 7"
    )
    assert ledger.stock_levels(store, lays.sku_id).godown == 6
    assert db_value("SELECT note FROM stock_movement WHERE movement_id = %s", movement_id) == (
        "expired batch 7"
    )
    assert _count(db_value, store, "write_off_godown") == 1


def test_write_off_from_a_rack_lowers_what_the_rack_should_hold(
    ledger, manager, lays, lane, store, clock
):
    ledger.receive_stock(manager, store_id=store, sku_id=lays.sku_id, quantity=10)
    ledger.restock_lane(manager, lane, 10)
    ledger.write_off(
        manager, store_id=store, sku_id=lays.sku_id, quantity=2, note="crushed", lane_id=lane
    )
    levels = ledger.stock_levels(store, lays.sku_id)
    assert (levels.godown, levels.shelf_expected) == (0, 8)


def test_movement_time_is_the_servers_and_cannot_be_back_dated(
    ledger, manager, lays, store, clock, db_value
):
    with pytest.raises(TypeError):
        ledger.receive_stock(  # type: ignore[call-arg]
            manager,
            store_id=store,
            sku_id=lays.sku_id,
            quantity=5,
            occurred_at=clock.now - timedelta(days=3),
        )
    movement_id = ledger.receive_stock(manager, store_id=store, sku_id=lays.sku_id, quantity=5)
    assert (
        db_value("SELECT occurred_at FROM stock_movement WHERE movement_id = %s", movement_id)
        == clock.now
    )


@pytest.mark.parametrize("quantity", [0, -3, True, 1.5, "5", 10**7, None])
def test_bad_quantities_are_refused(ledger, manager, lays, store, quantity, db_value):
    with pytest.raises(InvalidEvent):
        ledger.receive_stock(manager, store_id=store, sku_id=lays.sku_id, quantity=quantity)
    assert _count(db_value, store) == 0


def test_unknown_lane_or_product_is_refused(ledger, manager, store):
    with pytest.raises(UnknownReference):
        ledger.restock_lane(manager, uuid.uuid4(), 1)
    with pytest.raises(UnknownReference):
        ledger.receive_stock(manager, store_id=store, sku_id=uuid.uuid4(), quantity=1)
    with pytest.raises(UnknownReference):
        ledger.stock_levels(store, uuid.uuid4())


def test_non_admins_learn_nothing_about_lanes(ledger, make_user, login):
    cashier = login(make_user("cashier")).actor
    with pytest.raises(PermissionDenied):  # denied before the lane is even looked up
        ledger.restock_lane(cashier, uuid.uuid4(), 1)


# ------------------------------------------------------------------ stock levels


def test_lanes_without_a_camera_count_make_the_level_incomplete(
    ledger, lays, lane, make_lane, store
):
    make_lane(lays, opening=5)
    levels = ledger.stock_levels(store, lays.sku_id)
    assert levels.lanes_total == 2 and levels.lanes_observed == 0
    assert levels.shelf_observed is None and levels.gap is None
    assert levels.shelf_expected == 5


def test_two_lanes_of_one_product_are_added_together(ledger, lays, make_lane, store, clock):
    first, second = make_lane(lays, opening=10), make_lane(lays, opening=6)
    for lane_id, count in ((first, 9), (second, 6)):
        clock.advance(seconds=1)
        ledger.ingest_shelf_event(
            lane_id,
            ts=clock.now,
            count_before=10 if lane_id == first else 6,
            count_after=count,
            confidence=1,
            source="simulator",
        )
    levels = ledger.stock_levels(store, lays.sku_id)
    assert levels.shelf_expected == 16 and levels.shelf_observed == 15 and levels.gap == 1


def test_levels_can_be_read_as_of_an_earlier_time(ledger, manager, lays, lane, store, clock):
    start = clock.now
    ledger.receive_stock(manager, store_id=store, sku_id=lays.sku_id, quantity=10)
    clock.advance(minutes=10)
    ledger.restock_lane(manager, lane, 10)
    assert ledger.stock_levels(store, lays.sku_id, as_of=start - timedelta(seconds=1)).godown == 0
    assert ledger.stock_levels(store, lays.sku_id, as_of=start).godown == 10
    assert ledger.stock_levels(store, lays.sku_id).godown == 0
