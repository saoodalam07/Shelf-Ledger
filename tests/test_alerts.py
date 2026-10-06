"""Shelf alerts (M2): a product on the wrong rack, and the staff who move it back."""

import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from types import SimpleNamespace

import psycopg
import pytest

from shelfledger.alerts import (
    AlertSettings,
    AlertState,
    InvalidAlertChange,
    InvalidInput,
    InvalidSighting,
    Resolution,
    ShelfAlertService,
    UnknownAlert,
)
from shelfledger.identity import PermissionDenied, connect_with
from shelfledger.ledger import Candidate


@pytest.fixture
def alerts(app_url, service, ledger, clock) -> ShelfAlertService:
    return ShelfAlertService(connect_with(app_url), service, ledger, clock=clock)


@pytest.fixture
def staff(make_user, login):
    return login(make_user("floor_staff")).actor


@pytest.fixture
def manager(make_user, login):
    return login(make_user("manager")).actor


@pytest.fixture
def shop(make_sku, make_lane, make_track):
    lays = make_sku("Lays Masala 30g")
    choc = make_sku("Dairy Milk")
    return SimpleNamespace(
        lays=lays,
        choc=choc,
        lane_lays=make_lane(lays, opening=10),
        lane_choc=make_lane(choc, opening=10),
        a=make_track(),
        b=make_track(),
    )


@pytest.fixture
def take(ledger, clock):
    def _take(lane, before, after, *who):
        clock.advance(seconds=1)
        return ledger.ingest_shelf_event(
            lane,
            ts=clock.now,
            count_before=before,
            count_after=after,
            confidence=0.95,
            source="simulator",
            candidates=[Candidate(t, s) for t, s in who],
        )

    return _take


@pytest.fixture
def misplaced(alerts, shop, take):
    """a took a chocolate and left it on the Lays rack: the camera sees it there."""
    taken = take(shop.lane_choc, 10, 9, (shop.a, 0.9))
    sighting = alerts.report_sighting(shop.lane_lays, shop.choc.sku_id, 1, track_id=shop.a)
    return SimpleNamespace(taken=taken, sighting=sighting)


# ------------------------------------------------------------------ the camera sees it


def test_a_sighting_opens_an_alert_that_tells_staff_what_to_move(
    alerts, staff, store, shop, misplaced, audit_rows
):
    assert misplaced.sighting.is_new and misplaced.sighting.linked_units == 1
    (alert,) = alerts.list_alerts(staff, store)
    assert (alert.product, alert.quantity, alert.state) == ("Dairy Milk", 1, AlertState.OPEN)
    assert alert.home_racks and alert.found_rack not in alert.home_racks
    assert "Please put it back on" in alert.message and "Dairy Milk" in alert.message
    opened = audit_rows(action="shelf_alert.opened", object_like=f"shelf_alert:{alert.alert_id}")
    assert len(opened) == 1


def test_the_unit_is_misplaced_not_missing_so_the_exit_does_not_alert(
    ledger, shop, misplaced, entry_state, clock
):
    assert entry_state(misplaced.taken.entry_ids[0]) == "Misplaced"
    crossing = ledger.record_line_crossing(shop.a, "exit", "outbound", clock.now)
    assert crossing.escalation is None


def test_seeing_the_same_item_again_updates_the_alert_not_adds_one(
    alerts, staff, store, shop, misplaced, clock
):
    clock.advance(minutes=1)
    again = alerts.report_sighting(shop.lane_lays, shop.choc.sku_id, 1)
    assert not again.is_new and again.alert_id == misplaced.sighting.alert_id
    assert again.linked_units == 0  # nothing new to link
    assert len(alerts.list_alerts(staff, store)) == 1


def test_seeing_more_units_raises_the_quantity_and_links_only_the_new_ones(
    alerts, staff, store, shop, misplaced, take
):
    take(shop.lane_choc, 9, 8, (shop.b, 0.9))  # b takes one more and also leaves it
    more = alerts.report_sighting(shop.lane_lays, shop.choc.sku_id, 2, track_id=shop.b)
    assert more.quantity == 2 and more.linked_units == 1
    (alert,) = alerts.list_alerts(staff, store)
    assert alert.quantity == 2


def test_an_item_that_belongs_on_the_rack_is_not_a_sighting(alerts, shop):
    with pytest.raises(InvalidSighting, match="belongs on this rack"):
        alerts.report_sighting(shop.lane_lays, shop.lays.sku_id, 1)


def test_unknown_rack_or_product_is_refused(alerts, shop):
    with pytest.raises(InvalidSighting):
        alerts.report_sighting(uuid.uuid4(), shop.choc.sku_id, 1)
    with pytest.raises(InvalidSighting):
        alerts.report_sighting(shop.lane_lays, uuid.uuid4(), 1)


@pytest.mark.parametrize("bad", [0, -1, 101, True, 1.5, "2"])
def test_a_silly_quantity_is_refused(alerts, shop, bad):
    with pytest.raises(InvalidInput):
        alerts.report_sighting(shop.lane_lays, shop.choc.sku_id, bad)


def test_an_item_nobody_took_still_gets_an_alert(alerts, staff, store, shop):
    result = alerts.report_sighting(shop.lane_lays, shop.choc.sku_id, 1)  # nothing was missing
    assert result.is_new and result.linked_units == 0
    assert len(alerts.list_alerts(staff, store)) == 1


def test_two_cameras_reporting_at_once_make_one_alert(alerts, staff, store, shop):
    def report(_):
        return alerts.report_sighting(shop.lane_lays, shop.choc.sku_id, 1).alert_id

    with ThreadPoolExecutor(4) as pool:
        ids = set(pool.map(report, range(8)))
    assert len(ids) == 1 and len(alerts.list_alerts(staff, store)) == 1


# ------------------------------------------------------------------ staff move it back


def test_staff_moving_it_back_fixes_the_alert_and_returns_the_unit(
    alerts, staff, store, shop, misplaced, entry_state, audit_rows
):
    (alert,) = alerts.list_alerts(staff, store)
    done = alerts.mark_moved_back(staff, alert.alert_id)
    assert (done.state, done.quantity_left, done.returned_units) == (AlertState.FIXED, 0, 1)
    assert entry_state(misplaced.taken.entry_ids[0]) == "Returned"
    assert alerts.list_alerts(staff, store) == []
    view = alerts.get_alert(staff, alert.alert_id)
    assert view.resolution is Resolution.MOVED_BACK
    actions = [r[0] for r in audit_rows(object_like=f"ledger_entry:{misplaced.taken.entry_ids[0]}")]
    assert actions[-1] == "ledger.entry.returned"
    assert audit_rows(action="shelf_alert.moved_back", user_id=staff.user_id)


def test_moving_back_only_some_keeps_the_alert_open_for_the_rest(
    alerts, staff, store, shop, take, entry_state
):
    first = take(shop.lane_choc, 10, 9, (shop.a, 0.9))
    second = take(shop.lane_choc, 9, 8, (shop.b, 0.9))
    alerts.report_sighting(shop.lane_lays, shop.choc.sku_id, 1, track_id=shop.a)
    alerts.report_sighting(shop.lane_lays, shop.choc.sku_id, 2, track_id=shop.b)
    (alert,) = alerts.list_alerts(staff, store)
    part = alerts.mark_moved_back(staff, alert.alert_id, 1)
    assert (part.state, part.quantity_left, part.returned_units) == (AlertState.OPEN, 1, 1)
    assert entry_state(first.entry_ids[0]) == "Returned"  # the oldest unit goes first
    assert entry_state(second.entry_ids[0]) == "Misplaced"
    rest = alerts.mark_moved_back(staff, alert.alert_id)
    assert rest.state is AlertState.FIXED and entry_state(second.entry_ids[0]) == "Returned"


def test_you_cannot_move_back_more_than_the_alert_holds(alerts, staff, store, shop, misplaced):
    (alert,) = alerts.list_alerts(staff, store)
    for bad in (0, 2, -1, True, 1.0):
        with pytest.raises(InvalidInput):
            alerts.mark_moved_back(staff, alert.alert_id, bad)


def test_units_the_ledger_never_knew_about_still_fix_the_alert(alerts, staff, store, shop):
    alerts.report_sighting(shop.lane_lays, shop.choc.sku_id, 1)  # nobody was recorded taking it
    (alert,) = alerts.list_alerts(staff, store)
    done = alerts.mark_moved_back(staff, alert.alert_id)
    assert done.state is AlertState.FIXED and done.returned_units == 0


def test_only_units_left_on_that_rack_are_returned(
    alerts, staff, store, shop, take, entry_state, make_lane, make_sku
):
    elsewhere = make_lane(make_sku("Soap"), opening=5)
    taken = take(shop.lane_choc, 10, 9, (shop.a, 0.9))
    alerts.report_sighting(elsewhere, shop.choc.sku_id, 1, track_id=shop.a)  # left on the soap rack
    other = alerts.report_sighting(shop.lane_lays, shop.choc.sku_id, 1)  # a different unit, no link
    done = alerts.mark_moved_back(staff, other.alert_id)
    assert done.returned_units == 0
    assert entry_state(taken.entry_ids[0]) == "Misplaced"  # the soap-rack unit is untouched


def test_a_finished_alert_cannot_be_fixed_again(alerts, staff, store, shop, misplaced):
    (alert,) = alerts.list_alerts(staff, store)
    alerts.mark_moved_back(staff, alert.alert_id)
    with pytest.raises(InvalidAlertChange, match="already fixed"):
        alerts.mark_moved_back(staff, alert.alert_id)
    with pytest.raises(InvalidAlertChange):
        alerts.cannot_find(staff, alert.alert_id, "looked again")


def test_the_alert_and_the_ledger_change_together_or_not_at_all(
    alerts, staff, store, shop, misplaced, entry_state, monkeypatch
):
    (alert,) = alerts.list_alerts(staff, store)

    def broken(*args, **kwargs):
        raise RuntimeError("database trouble")

    monkeypatch.setattr(alerts._ledger, "return_misplaced_in", broken)
    with pytest.raises(RuntimeError):
        alerts.mark_moved_back(staff, alert.alert_id)
    assert alerts.get_alert(staff, alert.alert_id).state is AlertState.OPEN
    assert entry_state(misplaced.taken.entry_ids[0]) == "Misplaced"


# ------------------------------------------------------------- cannot find, escalate, close


def test_staff_who_cannot_find_it_send_it_to_the_manager(
    alerts, staff, manager, store, shop, misplaced, audit_rows
):
    (alert,) = alerts.list_alerts(staff, store)
    view = alerts.cannot_find(staff, alert.alert_id, "looked on every Lays shelf")
    assert view.state is AlertState.ESCALATED and "could not find it" in view.escalated_why
    assert [a.alert_id for a in alerts.list_alerts(manager, store)] == [alert.alert_id]
    with pytest.raises(InvalidAlertChange, match="with the manager"):
        alerts.cannot_find(staff, alert.alert_id, "still nothing")
    assert audit_rows(action="shelf_alert.escalated", user_id=staff.user_id)


def test_cannot_find_needs_a_note(alerts, staff, store, shop, misplaced):
    (alert,) = alerts.list_alerts(staff, store)
    for bad in (None, "", "  ", "ab", "x" * 201):
        with pytest.raises(InvalidInput):
            alerts.cannot_find(staff, alert.alert_id, bad)


def test_an_alert_nobody_deals_with_goes_to_the_manager_after_the_set_time(
    alerts, staff, store, shop, misplaced, clock, audit_rows
):
    clock.advance(minutes=29)
    assert alerts.escalate_stale(store) == 0
    clock.advance(minutes=2)
    assert alerts.escalate_stale(store) == 1
    (alert,) = alerts.list_alerts(staff, store)
    assert alert.state is AlertState.ESCALATED and "30 minutes" in alert.escalated_why
    assert alerts.escalate_stale(store) == 0  # once is enough
    assert audit_rows(action="shelf_alert.escalated", object_like=f"shelf_alert:{alert.alert_id}")


def test_seeing_it_again_does_not_stop_the_clock_on_an_alert(alerts, store, shop, misplaced, clock):
    clock.advance(minutes=20)
    alerts.report_sighting(shop.lane_lays, shop.choc.sku_id, 1)
    clock.advance(minutes=11)
    assert alerts.escalate_stale(store) == 1  # measured from the first sighting


def test_the_escalation_time_is_a_setting(app_url, service, ledger, clock, shop, staff, store):
    quick = ShelfAlertService(
        connect_with(app_url), service, ledger, clock=clock, settings=AlertSettings(5)
    )
    quick.report_sighting(shop.lane_lays, shop.choc.sku_id, 1)
    clock.advance(minutes=6)
    assert quick.escalate_stale(store) == 1
    with pytest.raises(ValueError):
        AlertSettings(0)
    with pytest.raises(ValueError):
        AlertSettings(max_quantity=0)


def test_an_escalated_alert_can_still_be_fixed_when_the_item_turns_up(
    alerts, staff, store, shop, misplaced, entry_state
):
    (alert,) = alerts.list_alerts(staff, store)
    alerts.cannot_find(staff, alert.alert_id, "not on the shelf")
    done = alerts.mark_moved_back(staff, alert.alert_id)
    assert done.state is AlertState.FIXED
    assert entry_state(misplaced.taken.entry_ids[0]) == "Returned"


def test_only_a_manager_closes_an_alert_and_needs_a_reason(
    alerts, staff, manager, store, shop, misplaced, entry_state, audit_rows
):
    (alert,) = alerts.list_alerts(staff, store)
    with pytest.raises(PermissionDenied):
        alerts.close_alert(staff, alert.alert_id, "I give up")
    for bad in (None, "", "no"):
        with pytest.raises(InvalidInput):
            alerts.close_alert(manager, alert.alert_id, bad)
    alerts.cannot_find(staff, alert.alert_id, "not on the shelf")
    view = alerts.close_alert(manager, alert.alert_id, "checked the camera, it is gone")
    assert (view.state, view.resolution) == (AlertState.CLOSED, Resolution.NOT_FOUND)
    assert view.note == "checked the camera, it is gone"
    # closing does not hide the unit: it is still not accounted for in the ledger
    assert entry_state(misplaced.taken.entry_ids[0]) == "Misplaced"
    assert audit_rows(action="shelf_alert.closed", user_id=manager.user_id)
    with pytest.raises(InvalidAlertChange):
        alerts.close_alert(manager, alert.alert_id, "again")


def test_a_manager_may_close_an_open_alert_too(alerts, manager, store, shop, misplaced):
    (alert,) = alerts.list_alerts(manager, store)
    view = alerts.close_alert(manager, alert.alert_id, "a display item, left on purpose")
    assert view.resolution is Resolution.MANAGER_CLOSED


def test_when_the_camera_sees_it_gone_the_alert_closes_but_the_ledger_is_left_alone(
    alerts, staff, store, shop, misplaced, entry_state, audit_rows
):
    assert alerts.camera_saw_gone(shop.lane_lays, shop.choc.sku_id) is True
    assert alerts.list_alerts(staff, store) == []
    (alert,) = alerts.list_alerts(staff, store, states=[AlertState.FIXED])
    assert alert.resolution is Resolution.CAMERA_SAW_IT_GONE
    # a customer may have picked it up: the unit stays unaccounted for until a person says so
    assert entry_state(misplaced.taken.entry_ids[0]) == "Misplaced"
    assert alerts.camera_saw_gone(shop.lane_lays, shop.choc.sku_id) is False
    assert audit_rows(action="shelf_alert.camera_saw_gone")


def test_a_new_sighting_after_a_fix_opens_a_fresh_alert(alerts, staff, store, shop, misplaced):
    (first,) = alerts.list_alerts(staff, store)
    alerts.mark_moved_back(staff, first.alert_id)
    again = alerts.report_sighting(shop.lane_lays, shop.choc.sku_id, 1)
    assert again.is_new and again.alert_id != first.alert_id


# ------------------------------------------------------------------ who may do what


def test_only_floor_staff_and_managers_see_alerts(alerts, store, shop, misplaced, make_user, login):
    for role in ("floor_staff", "manager"):
        assert alerts.list_alerts(login(make_user(role)).actor, store)
    for role in ("cashier", "reviewer", "admin", "ml_engineer"):
        with pytest.raises(PermissionDenied):
            alerts.list_alerts(login(make_user(role)).actor, store)


def test_a_manager_looks_but_does_not_move_things(alerts, manager, store, shop, misplaced):
    (alert,) = alerts.list_alerts(manager, store)
    with pytest.raises(PermissionDenied):
        alerts.mark_moved_back(manager, alert.alert_id)
    with pytest.raises(PermissionDenied):
        alerts.cannot_find(manager, alert.alert_id, "not here")


def test_staff_of_another_store_are_refused_and_it_is_audited(
    alerts, store, shop, misplaced, staff, make_user, login, audit_rows
):
    (alert,) = alerts.list_alerts(staff, store)
    other = login(make_user("floor_staff", store_id=f"o-{uuid.uuid4().hex[:8]}")).actor
    for call in (
        lambda: alerts.list_alerts(other, store),
        lambda: alerts.get_alert(other, alert.alert_id),
        lambda: alerts.mark_moved_back(other, alert.alert_id),
        lambda: alerts.cannot_find(other, alert.alert_id, "not mine"),
    ):
        with pytest.raises(PermissionDenied):
            call()
    denied = audit_rows(user_id=other.user_id, action="permission.denied")
    assert len(denied) >= 4 and all("store mismatch" in r[2] for r in denied[-4:])
    assert alerts.get_alert(staff, alert.alert_id).state is AlertState.OPEN


def test_an_unknown_alert_tells_staff_and_nobody_else(alerts, staff, make_user, login):
    with pytest.raises(UnknownAlert):
        alerts.get_alert(staff, uuid.uuid4())
    with pytest.raises(PermissionDenied):
        alerts.get_alert(login(make_user("cashier")).actor, uuid.uuid4())


# --------------------------------------------------------------------- privacy


def test_an_alert_never_holds_a_person(owner_url, alerts, store, shop, misplaced, staff):
    (alert,) = alerts.list_alerts(staff, store)
    with psycopg.connect(owner_url) as conn:
        columns = {
            r[0]
            for r in conn.execute(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_name = 'shelf_alert'"
            ).fetchall()
        }
    assert not {c for c in columns if "track" in c or "person" in c or "clip" in c}
    shown = repr(alert) + alert.message
    assert str(shop.a) not in shown and str(shop.b) not in shown


def test_the_wording_is_a_task_not_an_accusation(alerts, store, shop, misplaced, staff):
    (alert,) = alerts.list_alerts(staff, store)
    text = alert.message.lower()
    for word in ("theft", "steal", "stole", "thief", "suspect", "customer"):
        assert word not in text


def test_old_alerts_are_listed_oldest_first(alerts, staff, store, shop, make_lane, make_sku, clock):
    other = make_lane(make_sku("Soap"), opening=5)
    first = alerts.report_sighting(shop.lane_lays, shop.choc.sku_id, 1)
    clock.advance(minutes=1)
    second = alerts.report_sighting(other, shop.choc.sku_id, 1)
    ids = [a.alert_id for a in alerts.list_alerts(staff, store)]
    assert ids == [first.alert_id, second.alert_id]
    assert timedelta(minutes=1)


def test_a_sighting_without_a_name_never_hides_someones_missing_unit(
    alerts, shop, take, entry_state
):
    taken = take(shop.lane_choc, 10, 9, (shop.a, 0.9))  # exactly one unit is missing
    result = alerts.report_sighting(shop.lane_lays, shop.choc.sku_id, 1)  # nobody is named
    assert result.linked_units == 0
    assert entry_state(taken.entry_ids[0]) == "Pending"  # still missing, still counts at the exit


def test_a_failure_after_the_ledger_change_undoes_both(
    alerts, staff, store, shop, misplaced, entry_state, monkeypatch
):
    (alert,) = alerts.list_alerts(staff, store)

    def broken(*args, **kwargs):
        raise RuntimeError("audit trouble")

    monkeypatch.setattr(alerts, "_audit", broken)
    with pytest.raises(RuntimeError):
        alerts.mark_moved_back(staff, alert.alert_id)
    monkeypatch.undo()
    assert alerts.get_alert(staff, alert.alert_id).state is AlertState.OPEN
    assert entry_state(misplaced.taken.entry_ids[0]) == "Misplaced"
