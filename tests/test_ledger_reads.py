"""The two reads the screens need: every lane of the store, and the stock of every product."""

import uuid

import pytest

from shelfledger.identity import PermissionDenied


@pytest.fixture
def people(make_user, login):
    return {
        role: login(make_user(role)).actor
        for role in ("cashier", "floor_staff", "manager", "reviewer", "admin", "ml_engineer")
    }


@pytest.fixture
def shop(make_sku, make_lane):
    a, b = make_sku("Biscuits"), make_sku("Atta")
    return a, b, make_lane(a, opening=4), make_lane(b, opening=7), make_lane(a, opening=1)


def test_lists_every_lane_with_its_product(ledger, people, shop, store):
    a, b, lane_a, lane_b, lane_a2 = shop
    lanes = ledger.list_lanes(people["manager"], store)
    assert {x.lane_id for x in lanes} == {lane_a, lane_b, lane_a2}
    by_id = {x.lane_id: x for x in lanes}
    assert by_id[lane_a].product == "Biscuits" and by_id[lane_b].product == "Atta"
    assert by_id[lane_a].sku_id == a.sku_id and by_id[lane_a].barcode == a.barcode


@pytest.mark.parametrize("role", ["floor_staff", "manager", "reviewer"])
def test_these_roles_may_list_lanes(ledger, people, shop, store, role):
    assert len(ledger.list_lanes(people[role], store)) == 3


@pytest.mark.parametrize("role", ["cashier", "admin", "ml_engineer"])
def test_other_roles_may_not(ledger, people, shop, store, role):
    with pytest.raises(PermissionDenied):
        ledger.list_lanes(people[role], store)


def test_a_manager_cannot_list_another_stores_lanes(ledger, people, shop):
    with pytest.raises(PermissionDenied):
        ledger.list_lanes(people["manager"], f"other-{uuid.uuid4().hex[:8]}")


def test_stock_overview_has_one_row_per_product(ledger, people, shop, store):
    rows = dict(ledger.stock_overview(people["manager"], store))
    assert set(rows) == {"Biscuits", "Atta"}
    assert rows["Biscuits"].shelf_expected == 5 and rows["Atta"].shelf_expected == 7


@pytest.mark.parametrize("role", ["cashier", "floor_staff", "admin", "ml_engineer"])
def test_stock_overview_is_for_manager_and_reviewer_only(ledger, people, shop, store, role):
    with pytest.raises(PermissionDenied):
        ledger.stock_overview(people[role], store)
    assert ledger.stock_overview(people["reviewer"], store)


def test_stock_overview_refuses_another_store(ledger, people, shop):
    with pytest.raises(PermissionDenied):
        ledger.stock_overview(people["reviewer"], "somewhere-else")


def test_an_empty_store_gives_empty_lists(ledger, make_user, login):
    manager = login(make_user("manager", store_id=f"empty-{uuid.uuid4().hex[:8]}")).actor
    assert ledger.list_lanes(manager, manager.store_id) == []
    assert ledger.stock_overview(manager, manager.store_id) == []
