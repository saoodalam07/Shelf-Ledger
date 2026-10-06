"""A rack count that rises can confirm a put-back, but never decides alone."""

from datetime import timedelta
from types import SimpleNamespace

import pytest

from shelfledger.identity import connect_with
from shelfledger.ledger import Candidate, LedgerService, LedgerSettings


@pytest.fixture
def shop(ledger, make_sku, make_lane, make_track):
    lays = make_sku("Lays Masala 30g")
    return SimpleNamespace(
        lays=lays,
        lane=make_lane(lays, opening=10),
        other_lane=make_lane(make_sku("Dairy Milk"), opening=10),
        a=make_track(),
        b=make_track(),
        c=make_track(),
    )


@pytest.fixture
def see(ledger, clock):
    """The rack camera reports a new count; `who` lists (track, score) pairs near the rack."""

    def _see(lane, before, after, *who):
        clock.advance(seconds=1)
        return ledger.ingest_shelf_event(
            lane,
            ts=clock.now,
            count_before=before,
            count_after=after,
            confidence=0.95,
            source="simulator",
            candidates=[Candidate(track, score) for track, score in who],
        )

    return _see


def test_one_person_at_the_rack_when_the_count_rises_gets_their_unit_back(
    shop, see, entry_state, db_value
):
    taken = see(shop.lane, 10, 9, (shop.a, 0.9))
    back = see(shop.lane, 9, 10, (shop.a, 0.9))
    assert back.returned_entry_ids == taken.entry_ids
    assert entry_state(taken.entry_ids[0]) == "Returned"
    why = db_value(
        "SELECT resolution_ref FROM ledger_entry WHERE entry_id = %s", taken.entry_ids[0]
    )
    assert "rack count rose" in why


def test_a_returned_unit_causes_no_review_at_the_exit(shop, see, ledger, clock):
    see(shop.lane, 10, 9, (shop.a, 0.9))
    see(shop.lane, 9, 10, (shop.a, 0.9))
    assert ledger.record_line_crossing(shop.a, "exit", "outbound", clock.now).escalation is None


def test_a_rise_with_nobody_near_settles_nothing(shop, see, entry_state, audit_rows):
    taken = see(shop.lane, 10, 9, (shop.a, 0.9))
    back = see(shop.lane, 9, 10)
    assert back.returned_entry_ids == ()
    assert entry_state(taken.entry_ids[0]) == "Pending"
    assert any(
        "nobody clearly stood" in (r[2] or "") for r in audit_rows(action="ledger.ambiguous")
    )


def test_two_people_tied_at_the_rack_settle_nothing(shop, see, entry_state, audit_rows):
    taken = see(shop.lane, 10, 9, (shop.a, 0.9))
    back = see(shop.lane, 9, 10, (shop.a, 0.8), (shop.b, 0.8))
    assert back.returned_entry_ids == ()
    assert entry_state(taken.entry_ids[0]) == "Pending"
    assert any("tied" in (r[2] or "") for r in audit_rows(action="ledger.ambiguous"))


def test_someone_else_standing_nearly_as_close_settles_nothing(shop, see, entry_state):
    taken = see(shop.lane, 10, 9, (shop.a, 0.9))
    back = see(shop.lane, 9, 10, (shop.a, 0.9), (shop.b, 0.6))
    assert back.returned_entry_ids == ()
    assert entry_state(taken.entry_ids[0]) == "Pending"


def test_someone_far_away_does_not_block_the_return(shop, see, entry_state):
    taken = see(shop.lane, 10, 9, (shop.a, 0.9))
    back = see(shop.lane, 9, 10, (shop.a, 0.9), (shop.b, 0.2))
    assert back.returned_entry_ids == taken.entry_ids
    assert entry_state(taken.entry_ids[0]) == "Returned"


def test_a_stranger_at_the_rack_cannot_clear_someone_elses_unit(shop, see, entry_state):
    taken = see(shop.lane, 10, 9, (shop.a, 0.9))
    back = see(shop.lane, 9, 10, (shop.b, 0.9))  # b took nothing, a is not seen putting back
    assert back.returned_entry_ids == ()
    assert entry_state(taken.entry_ids[0]) == "Pending"


def test_a_unit_the_camera_could_not_give_to_one_person_is_not_returned(shop, see, entry_state):
    taken = see(shop.lane, 10, 9, (shop.a, 0.8), (shop.b, 0.8))  # a tie: whose is it?
    back = see(shop.lane, 9, 10, (shop.a, 0.9))
    assert back.returned_entry_ids == ()
    assert entry_state(taken.entry_ids[0]) == "Pending"


def test_a_unit_most_likely_taken_by_someone_else_is_not_returned(shop, see, entry_state):
    taken = see(shop.lane, 10, 9, (shop.b, 0.9), (shop.a, 0.4))  # a only a bystander
    back = see(shop.lane, 9, 10, (shop.a, 0.9))
    assert back.returned_entry_ids == ()
    assert entry_state(taken.entry_ids[0]) == "Pending"


def test_only_as_many_units_return_as_the_count_rose(shop, see, entry_state):
    first = see(shop.lane, 10, 9, (shop.a, 0.9))
    second = see(shop.lane, 9, 8, (shop.a, 0.9))
    back = see(shop.lane, 8, 9, (shop.a, 0.9))
    assert back.returned_entry_ids == first.entry_ids  # the oldest unit, one for a rise of one
    assert entry_state(first.entry_ids[0]) == "Returned"
    assert entry_state(second.entry_ids[0]) == "Pending"


def test_a_rise_bigger_than_what_the_person_holds_returns_only_their_units(shop, see, entry_state):
    mine = see(shop.lane, 10, 9, (shop.a, 0.9))
    theirs = see(shop.lane, 9, 8, (shop.b, 0.9))
    back = see(shop.lane, 8, 10, (shop.a, 0.9))  # two up: one is a's, the other is unexplained
    assert back.returned_entry_ids == mine.entry_ids
    assert entry_state(theirs.entry_ids[0]) == "Pending"


def test_units_from_another_lane_are_untouched(shop, see, entry_state):
    taken = see(shop.other_lane, 10, 9, (shop.a, 0.9))
    see(shop.lane, 10, 11, (shop.a, 0.9))
    assert entry_state(taken.entry_ids[0]) == "Pending"


def test_units_already_sent_to_review_are_not_touched(shop, see, ledger, clock, entry_state):
    taken = see(shop.lane, 10, 9, (shop.a, 0.9))
    ledger.record_line_crossing(shop.a, "exit", "outbound", clock.now)
    assert entry_state(taken.entry_ids[0]) == "OpenCase"
    back = see(shop.lane, 9, 10, (shop.a, 0.9))
    assert back.returned_entry_ids == ()
    assert entry_state(taken.entry_ids[0]) == "OpenCase"  # a person decides that one


def test_a_review_case_stays_open_even_when_other_units_wait_on_the_lane(
    shop, see, ledger, clock, entry_state
):
    flagged = see(shop.lane, 10, 9, (shop.a, 0.9))
    ledger.record_line_crossing(shop.a, "exit", "outbound", clock.now)
    waiting = see(shop.lane, 9, 8, (shop.b, 0.9))  # keeps the lane "busy" with a Pending unit
    back = see(shop.lane, 8, 9, (shop.a, 0.9))
    assert back.returned_entry_ids == ()
    assert entry_state(flagged.entry_ids[0]) == "OpenCase"
    assert entry_state(waiting.entry_ids[0]) == "Pending"


def test_a_fresh_restock_explains_the_rise_and_settles_nothing(
    shop, see, ledger, clock, make_user, login, store, entry_state, audit_rows
):
    manager = login(make_user("manager")).actor
    ledger.receive_stock(manager, store_id=store, sku_id=shop.lays.sku_id, quantity=50)
    taken = see(shop.lane, 10, 9, (shop.a, 0.9))
    ledger.restock_lane(manager, shop.lane, 1)
    back = see(shop.lane, 9, 10, (shop.a, 0.9))
    assert back.returned_entry_ids == ()
    assert entry_state(taken.entry_ids[0]) == "Pending"
    assert any("restock" in (r[2] or "") for r in audit_rows(action="ledger.ambiguous"))
    clock.advance(minutes=30)  # long ago: it no longer explains a later rise
    see(shop.lane, 10, 9, (shop.a, 0.9))
    later = see(shop.lane, 9, 10, (shop.a, 0.9))
    assert len(later.returned_entry_ids) == 1


def test_with_the_setting_off_only_the_camera_putback_counts(
    app_url, service, clock, make_sku, make_lane, make_track, entry_state
):
    camera_only = LedgerService(
        connect_with(app_url), service, clock=clock, settings=LedgerSettings(rise_confirm=False)
    )
    lane = make_lane(make_sku("Biscuit"), opening=10)
    track = make_track()
    clock.advance(seconds=1)
    taken = camera_only.ingest_shelf_event(
        lane, ts=clock.now, count_before=10, count_after=9, confidence=0.9,
        source="simulator", candidates=[Candidate(track, 0.9)],
    )  # fmt: skip
    clock.advance(seconds=1)
    back = camera_only.ingest_shelf_event(
        lane, ts=clock.now, count_before=9, count_after=10, confidence=0.9,
        source="simulator", candidates=[Candidate(track, 0.9)],
    )  # fmt: skip
    assert back.returned_entry_ids == ()
    assert entry_state(taken.entry_ids[0]) == "Pending"
    assert camera_only.record_return(lane, 1, track_id=track)  # the camera's own put-back works


def test_the_settings_refuse_nonsense():
    with pytest.raises(ValueError):
        LedgerSettings(rise_restock_minutes=0)
    with pytest.raises(ValueError):
        LedgerSettings(rise_dominance=1.0)
    with pytest.raises(ValueError):
        LedgerSettings(rise_dominance=-0.1)
    assert LedgerSettings().rise_confirm is True and timedelta(minutes=15)


# ----------------------------------------- one put-back, two reports, one unit


def test_camera_then_count_settle_one_unit_not_two(shop, see, ledger, entry_state):
    first = see(shop.lane, 10, 8, (shop.a, 0.9))  # two units taken in one go
    assert len(first.entry_ids) == 2
    back = see(shop.lane, 8, 9, (shop.a, 0.9))  # the count rises by one: one unit settled
    assert len(back.returned_entry_ids) == 1
    seen = ledger.record_return(shop.lane, 1, track_id=shop.a)  # the camera saw the same put-back
    assert seen == list(back.returned_entry_ids)  # it agrees; it does not return a second unit
    states = sorted(entry_state(e) for e in first.entry_ids)
    assert states == ["Pending", "Returned"]


def test_count_after_camera_settles_one_unit_not_two(shop, see, ledger, entry_state, db_value):
    first = see(shop.lane, 10, 8, (shop.a, 0.9))
    assert len(ledger.record_return(shop.lane, 1, track_id=shop.a)) == 1  # camera is first
    back = see(shop.lane, 8, 9, (shop.a, 0.9))
    assert back.returned_entry_ids == ()  # the count agrees with the camera, nothing more to return
    states = sorted(entry_state(e) for e in first.entry_ids)
    assert states == ["Pending", "Returned"]
    refs = [
        db_value("SELECT resolution_ref FROM ledger_entry WHERE entry_id = %s", e)
        for e in first.entry_ids
    ]
    assert any(r and "other witness agreed" in r for r in refs)


def test_two_real_put_backs_settle_two_units(shop, see, ledger, entry_state):
    first = see(shop.lane, 10, 8, (shop.a, 0.9))
    see(shop.lane, 8, 9, (shop.a, 0.9))
    ledger.record_return(shop.lane, 1, track_id=shop.a)
    see(shop.lane, 9, 10, (shop.a, 0.9))  # a second, different put-back
    assert [entry_state(e) for e in first.entry_ids] == ["Returned", "Returned"]


def test_an_old_return_does_not_absorb_a_new_put_back(shop, see, ledger, clock, entry_state):
    first = see(shop.lane, 10, 8, (shop.a, 0.9))
    ledger.record_return(shop.lane, 1, track_id=shop.a)
    clock.advance(minutes=10)  # long after: a different put-back
    back = see(shop.lane, 8, 9, (shop.a, 0.9))
    assert len(back.returned_entry_ids) == 1
    assert [entry_state(e) for e in first.entry_ids] == ["Returned", "Returned"]


def test_a_unit_already_agreed_on_cannot_absorb_a_second_report(shop, see, ledger, entry_state):
    first = see(shop.lane, 10, 8, (shop.a, 0.9))
    back = see(shop.lane, 8, 9, (shop.a, 0.9))  # the count settles one unit
    ledger.record_return(shop.lane, 1, track_id=shop.a)  # the camera agrees with that unit
    second = ledger.record_return(shop.lane, 1, track_id=shop.a)  # a genuine second put-back
    assert second and second != list(back.returned_entry_ids)
    assert [entry_state(e) for e in first.entry_ids] == ["Returned", "Returned"]
