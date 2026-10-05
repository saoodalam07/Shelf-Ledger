"""The life of a missing unit: pick, billing, return, misplaced, exit review and the sweep."""

import uuid
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from shelfledger.ledger import Candidate, InvalidEvent, UnknownReference


@pytest.fixture
def world(make_sku, make_lane, make_track):
    lays = make_sku("Lays Masala 30g")
    choc = make_sku("Dairy Milk")
    return SimpleNamespace(
        lays=lays,
        choc=choc,
        lane_lays=make_lane(lays, opening=10),
        lane_choc=make_lane(choc, opening=5),
        a=make_track(),
        b=make_track(),
        c=make_track(),
    )


@pytest.fixture
def pick(ledger, clock):
    """Camera sees a lane go from `before` to `after`; `who` lists (track, score) pairs."""

    def _pick(lane_id, before, after, *who):
        clock.advance(seconds=1)
        return ledger.ingest_shelf_event(
            lane_id,
            ts=clock.now,
            count_before=before,
            count_after=after,
            confidence=0.95,
            source="simulator",
            candidates=[Candidate(track, score) for track, score in who],
        )

    return _pick


@pytest.fixture
def bill(ledger, clock, store):
    def _bill(lines, tracks=None):
        return ledger.record_pos_bill(
            store_id=store,
            counter_id="c1",
            billed_at=clock.now,
            lines=lines,
            track_ids=tracks,
        )

    return _bill


# ---------------------------------------------------------------- shelf events


def test_a_drop_opens_one_pending_entry_per_missing_unit(world, pick, entry_state, db_value):
    result = pick(world.lane_lays, 10, 7, (world.a, 0.6), (world.b, 0.3), (world.c, 0.1))
    assert result.drop == 3 and result.rise == 0 and len(result.entry_ids) == 3
    assert all(entry_state(e) == "Pending" for e in result.entry_ids)
    units = [
        db_value("SELECT unit_no FROM ledger_entry WHERE entry_id = %s", e)
        for e in result.entry_ids
    ]
    assert units == [1, 2, 3]


def test_every_unit_lists_the_same_ranked_candidates(world, pick, db_value):
    result = pick(world.lane_lays, 10, 8, (world.a, 0.6), (world.b, 0.3), (world.c, 0.1))
    for entry_id in result.entry_ids:
        rows = db_value(
            "SELECT json_agg(json_build_array(track_id, rank) ORDER BY rank) "
            "FROM entry_candidate WHERE entry_id = %s",
            entry_id,
        )
        assert [(r[0], r[1]) for r in rows] == [
            (str(world.a), 1),
            (str(world.b), 2),
            (str(world.c), 3),
        ]


def test_a_rise_or_no_change_opens_nothing(world, pick):
    rise = pick(world.lane_lays, 5, 9)
    assert rise.rise == 4 and rise.drop == 0 and rise.entry_ids == ()
    assert pick(world.lane_lays, 9, 9).entry_ids == ()


def test_a_count_that_does_not_follow_the_last_one_is_flagged(world, pick, audit_rows):
    first = pick(world.lane_lays, 10, 9)
    assert first.discontinuity is False  # nothing to compare with yet
    assert pick(world.lane_lays, 9, 8).discontinuity is False
    odd = pick(world.lane_lays, 6, 5)  # the camera missed a drop from 8 to 6
    assert odd.discontinuity is True
    rows = audit_rows(action="shelf_event.discontinuity", object_like=f"shelf_event:{odd.event_id}")
    assert rows[0][2] == "previous count 8, event says 6"


@pytest.mark.parametrize(
    "change",
    [
        {"count_before": -1},
        {"count_after": -1},
        {"count_after": 1.5},
        {"count_after": True},
        {"confidence": 1.5},
        {"source": "magic"},
    ],
)
def test_bad_events_are_refused_and_leave_nothing_behind(ledger, world, clock, change, db_value):
    args = {
        "ts": clock.now,
        "count_before": 5,
        "count_after": 4,
        "confidence": 0.9,
        "source": "simulator",
    }
    args.update(change)
    with pytest.raises(InvalidEvent):
        ledger.ingest_shelf_event(world.lane_lays, **args)
    assert db_value("SELECT count(*) FROM shelf_event WHERE lane_id = %s", world.lane_lays) == 0


def test_event_time_needs_a_time_zone(ledger, world, clock):
    with pytest.raises(InvalidEvent, match="time zone"):
        ledger.ingest_shelf_event(
            world.lane_lays,
            ts=clock.now.replace(tzinfo=None),
            count_before=5,
            count_after=4,
            confidence=1,
            source="simulator",
        )


def test_candidates_must_be_real_tracks_of_the_same_store(
    ledger, world, pick, make_track, db_value
):
    other_store_track = make_track("another-store")
    for who in (
        [(uuid.uuid4(), 0.5)],  # unknown
        [(other_store_track, 0.5)],  # belongs to another store
        [(world.a, 0.5), (world.a, 0.4)],  # listed twice
        [(world.a, 1.5)],  # score out of range
        [(world.a, -0.1)],
    ):
        with pytest.raises(InvalidEvent):
            pick(world.lane_lays, 10, 9, *who)
    assert db_value("SELECT count(*) FROM shelf_event WHERE lane_id = %s", world.lane_lays) == 0


def test_unknown_lane_is_refused(ledger, clock):
    with pytest.raises(UnknownReference):
        ledger.ingest_shelf_event(
            uuid.uuid4(),
            ts=clock.now,
            count_before=2,
            count_after=1,
            confidence=1,
            source="simulator",
        )


# ------------------------------------------------------------------- billing


def test_billing_clears_the_oldest_units_of_that_person_first(
    world, pick, bill, entry_state, audit_rows
):
    first = pick(world.lane_lays, 10, 9, (world.a, 0.9))
    second = pick(world.lane_lays, 9, 8, (world.a, 0.9))
    result = bill([(world.lays.sku_id, 1)], [world.a])
    assert (result.cleared, result.shortfall, result.attributed) == (1, 0, True)
    assert entry_state(first.entry_ids[0]) == "Cleared"
    assert entry_state(second.entry_ids[0]) == "Pending"
    rows = audit_rows(object_like=f"ledger_entry:{first.entry_ids[0]}")
    assert rows[0][0] == "ledger.entry.cleared" and rows[0][2] == f"bill:{result.bill_id}"


def test_a_cleared_entry_has_a_finish_time(world, pick, bill, db_value, clock):
    event = pick(world.lane_lays, 10, 9, (world.a, 0.9))
    bill([(world.lays.sku_id, 1)], [world.a])
    assert (
        db_value("SELECT resolved_at FROM ledger_entry WHERE entry_id = %s", event.entry_ids[0])
        == clock.now
    )


def test_one_of_several_candidates_billing_clears_the_unit(world, pick, bill, entry_state):
    event = pick(world.lane_choc, 5, 4, (world.a, 0.6), (world.b, 0.3), (world.c, 0.1))
    result = bill([(world.choc.sku_id, 1)], [world.b])
    assert result.cleared == 1 and entry_state(event.entry_ids[0]) == "Cleared"


def test_someone_who_could_not_have_taken_it_clears_nothing(world, pick, bill, entry_state):
    event = pick(world.lane_lays, 10, 9, (world.a, 0.9))
    result = bill([(world.lays.sku_id, 1)], [world.b])
    assert result.cleared == 0 and result.shortfall == 1
    assert entry_state(event.entry_ids[0]) == "Pending"


def test_partial_billing_of_a_multi_unit_drop(world, pick, bill, entry_state):
    event = pick(world.lane_lays, 10, 7, (world.a, 0.9))
    result = bill([(world.lays.sku_id, 2)], [world.a])
    states = [entry_state(e) for e in event.entry_ids]
    assert result.cleared == 2 and states == ["Cleared", "Cleared", "Pending"]


def test_billing_more_than_was_picked_reports_the_shortfall(world, pick, bill):
    pick(world.lane_lays, 10, 9, (world.a, 0.9))
    result = bill([(world.lays.sku_id, 3)], [world.a])
    assert (result.cleared, result.shortfall) == (1, 2)  # the camera missed two picks


def test_other_products_are_not_touched(world, pick, bill, entry_state):
    lays = pick(world.lane_lays, 10, 9, (world.a, 0.9))
    bill([(world.choc.sku_id, 1)], [world.a])
    assert entry_state(lays.entry_ids[0]) == "Pending"


def test_a_bill_without_tracks_records_the_sale_but_clears_nothing(
    ledger, world, pick, bill, entry_state, store, db_value
):
    event = pick(world.lane_lays, 10, 9, (world.a, 0.9))
    result = bill([(world.lays.sku_id, 1)])
    assert (result.cleared, result.shortfall, result.attributed) == (0, 1, False)
    assert entry_state(event.entry_ids[0]) == "Pending"
    assert db_value("SELECT count(*) FROM pos_line WHERE bill_id = %s", result.bill_id) == 1


def test_lines_of_the_same_product_are_added_together(world, pick, bill):
    pick(world.lane_lays, 10, 7, (world.a, 0.9))
    result = bill([(world.lays.sku_id, 1), (world.lays.sku_id, 2)], [world.a])
    assert result.cleared == 3


def test_bad_bills_are_refused(ledger, world, bill, clock, store, db_value):
    with pytest.raises(InvalidEvent):
        bill([])
    with pytest.raises(InvalidEvent):
        bill([(world.lays.sku_id, 0)])
    with pytest.raises(UnknownReference):
        bill([(uuid.uuid4(), 1)])
    assert db_value("SELECT count(*) FROM pos_bill WHERE store_id = %s", store) == 0


def test_clear_units_needs_tracks(ledger, world, store):
    with pytest.raises(InvalidEvent):
        ledger.clear_units(store, world.lays.sku_id, 1, track_ids=[], ref="x")


def test_two_bills_at_the_same_time_take_different_units(ledger, world, pick, store, entry_state):
    event = pick(world.lane_lays, 10, 8, (world.a, 0.9))

    def bill_one(_):
        return ledger.clear_units(store, world.lays.sku_id, 1, track_ids=[world.a], ref="x")

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(bill_one, range(2)))
    cleared = [e for r in results for e in r.cleared]
    assert sorted(cleared) == sorted(event.entry_ids) and len(set(cleared)) == 2
    assert all(entry_state(e) == "Cleared" for e in event.entry_ids)


# --------------------------------------------------------------------- return


def test_a_person_putting_it_back_returns_the_unit(ledger, world, pick, entry_state, db_value):
    event = pick(world.lane_lays, 10, 9, (world.a, 0.9))
    returned = ledger.record_return(world.lane_lays, 1, track_id=world.a)
    assert returned == list(event.entry_ids) and entry_state(returned[0]) == "Returned"
    assert (
        db_value(
            "SELECT resolved_at IS NOT NULL FROM ledger_entry WHERE entry_id = %s", returned[0]
        )
        is True
    )


def test_someone_else_putting_something_back_does_not_return_it(ledger, world, pick, entry_state):
    event = pick(world.lane_lays, 10, 9, (world.a, 0.9))
    assert ledger.record_return(world.lane_lays, 1, track_id=world.b) == []
    assert entry_state(event.entry_ids[0]) == "Pending"


def test_a_return_without_a_person_only_closes_misplaced_units(ledger, world, pick, entry_state):
    event = pick(world.lane_lays, 10, 9, (world.a, 0.9))
    assert ledger.record_return(world.lane_lays, 1) == []  # nobody is named: not guessed
    assert entry_state(event.entry_ids[0]) == "Pending"


# ------------------------------------------------------------------ misplaced


def test_lays_found_on_the_chocolate_rack_then_put_back(
    ledger, world, pick, store, entry_state, db_value, audit_rows
):
    event = pick(world.lane_lays, 10, 9, (world.a, 0.9))
    moved = ledger.record_misplaced(store, world.lays.sku_id, world.lane_choc, track_id=world.a)
    assert moved == list(event.entry_ids) and entry_state(moved[0]) == "Misplaced"
    assert (
        db_value("SELECT misplaced_lane_id FROM ledger_entry WHERE entry_id = %s", moved[0])
        == world.lane_choc
    )
    # staff move it back to the lays rack
    returned = ledger.record_return(world.lane_lays, 1)
    assert returned == moved and entry_state(moved[0]) == "Returned"
    actions = [r[0] for r in audit_rows(object_like=f"ledger_entry:{moved[0]}")]
    assert actions == ["ledger.entry.misplaced", "ledger.entry.returned"]


def test_a_misplaced_unit_does_not_cause_an_exit_review(ledger, world, pick, store, clock):
    pick(world.lane_lays, 10, 9, (world.a, 0.9))
    ledger.record_misplaced(store, world.lays.sku_id, world.lane_choc, track_id=world.a)
    crossing = ledger.record_line_crossing(world.a, "exit", "outbound", clock.now)
    assert crossing.escalation is None


def test_without_a_person_misplaced_is_matched_only_when_unambiguous(
    ledger, world, pick, store, entry_state, audit_rows
):
    first = pick(world.lane_lays, 10, 9, (world.a, 0.9))
    second = pick(world.lane_lays, 9, 8, (world.b, 0.9))
    assert ledger.record_misplaced(store, world.lays.sku_id, world.lane_choc) == []
    assert entry_state(first.entry_ids[0]) == entry_state(second.entry_ids[0]) == "Pending"
    rows = audit_rows(action="ledger.ambiguous", object_like=f"lane:{world.lane_choc}")
    assert "2 pending" in rows[0][2]


def test_a_single_pending_unit_is_matched_even_without_a_person(
    ledger, world, pick, store, entry_state
):
    event = pick(world.lane_lays, 10, 9, (world.a, 0.9))
    moved = ledger.record_misplaced(store, world.lays.sku_id, world.lane_choc)
    assert moved == list(event.entry_ids) and entry_state(moved[0]) == "Misplaced"


def test_misplaced_needs_a_different_product_on_a_lane_of_the_same_store(
    ledger, world, make_lane, make_sku, store
):
    with pytest.raises(InvalidEvent, match="belongs on that lane"):
        ledger.record_misplaced(store, world.lays.sku_id, world.lane_lays)
    elsewhere = make_lane(make_sku("Other"), store_id="another-store")
    with pytest.raises(InvalidEvent, match="another store"):
        ledger.record_misplaced(store, world.lays.sku_id, elsewhere)


# ---------------------------------------------------------------- exit review


def test_three_people_one_chocolate_missing_and_nobody_pays(
    ledger, world, pick, clock, entry_state, db_value, audit_rows
):
    event = pick(world.lane_choc, 5, 4, (world.a, 0.6), (world.b, 0.3), (world.c, 0.1))
    entry_id = event.entry_ids[0]
    # a less likely candidate leaving does not start a review
    assert ledger.record_line_crossing(world.b, "exit", "outbound", clock.now).escalation is None
    assert entry_state(entry_id) == "Pending"
    # the most likely candidate leaving with the unit unpaid does
    review = ledger.record_line_crossing(world.a, "exit", "outbound", clock.now).escalation
    assert review is not None and review.entry_ids == (entry_id,)
    assert entry_state(entry_id) == "OpenCase"
    assert review.items == (("Dairy Milk", 1),)
    assert "review needed" in review.reason and "not a finding" in review.reason
    assert "stole" not in review.reason.lower() and "thief" not in review.reason.lower()
    assert db_value("SELECT state FROM case_record WHERE case_id = %s", review.case_id) == "Open"
    assert (
        db_value("SELECT case_id FROM ledger_entry WHERE entry_id = %s", entry_id) == review.case_id
    )
    actions = {r[0] for r in audit_rows(object_like=f"%{entry_id}")}
    assert "ledger.entry.escalated" in actions
    assert audit_rows(action="ledger.case.opened", object_like=f"case_record:{review.case_id}")


def test_an_honest_customer_who_paid_never_triggers_a_review(ledger, world, pick, bill, clock):
    pick(world.lane_choc, 5, 4, (world.a, 0.6), (world.b, 0.3))
    bill([(world.choc.sku_id, 1)], [world.a])
    crossing = ledger.record_line_crossing(world.a, "exit", "outbound", clock.now)
    assert crossing.escalation is None


def test_tied_candidates_are_reviewed_only_after_all_of_them_left(
    ledger, world, pick, clock, entry_state
):
    event = pick(world.lane_choc, 5, 4, (world.a, 0.5), (world.b, 0.5), (world.c, 0.1))
    first = ledger.record_line_crossing(world.b, "exit", "outbound", clock.now).escalation
    assert first is None and entry_state(event.entry_ids[0]) == "Pending"  # a is still inside
    second = ledger.record_line_crossing(world.a, "exit", "outbound", clock.now).escalation
    assert second is not None and entry_state(event.entry_ids[0]) == "OpenCase"


def test_a_tied_candidate_who_pays_after_the_other_left_is_not_flagged(
    ledger, world, pick, bill, clock, entry_state
):
    event = pick(world.lane_choc, 5, 4, (world.a, 0.5), (world.b, 0.5))
    assert ledger.record_line_crossing(world.b, "exit", "outbound", clock.now).escalation is None
    bill([(world.choc.sku_id, 1)], [world.a])
    assert entry_state(event.entry_ids[0]) == "Cleared"
    assert ledger.record_line_crossing(world.a, "exit", "outbound", clock.now).escalation is None


def test_a_sole_candidate_is_rank_one(ledger, world, pick, clock):
    pick(world.lane_lays, 10, 9, (world.a, 0.2))
    assert ledger.record_line_crossing(world.a, "exit", "outbound", clock.now).escalation


def test_all_units_of_one_person_become_a_single_case(ledger, world, pick, clock, db_value):
    pick(world.lane_lays, 10, 8, (world.a, 0.9))
    pick(world.lane_choc, 5, 4, (world.a, 0.9))
    review = ledger.record_line_crossing(world.a, "exit", "outbound", clock.now).escalation
    assert review is not None and len(review.entry_ids) == 3
    assert dict(review.items) == {"Lays Masala 30g": 2, "Dairy Milk": 1}
    assert db_value("SELECT count(*) FROM case_record WHERE case_id = %s", review.case_id) == 1


def test_only_the_exit_going_out_starts_a_review(ledger, world, pick, clock, entry_state):
    event = pick(world.lane_lays, 10, 9, (world.a, 0.9))
    for line, direction in (("billing", "outbound"), ("billing", "inbound"), ("exit", "inbound")):
        assert ledger.record_line_crossing(world.a, line, direction, clock.now).escalation is None
    assert entry_state(event.entry_ids[0]) == "Pending"  # nothing happens while shopping


def test_a_crossing_is_recorded_and_updates_the_track(ledger, world, clock, db_value):
    clock.advance(minutes=5)
    result = ledger.record_line_crossing(world.a, "billing", "outbound", clock.now)
    assert db_value(
        "SELECT line FROM line_crossing WHERE crossing_id = %s", result.crossing_id
    ) == ("billing")
    assert db_value("SELECT last_seen FROM person_track WHERE track_id = %s", world.a) == clock.now


def test_bad_crossings_are_refused(ledger, world, clock):
    with pytest.raises(UnknownReference):
        ledger.record_line_crossing(uuid.uuid4(), "exit", "outbound", clock.now)
    with pytest.raises(InvalidEvent):
        ledger.record_line_crossing(world.a, "window", "outbound", clock.now)
    with pytest.raises(InvalidEvent):
        ledger.record_line_crossing(world.a, "exit", "sideways", clock.now)


def test_units_with_no_candidates_never_start_an_exit_review(ledger, world, pick, clock):
    pick(world.lane_lays, 10, 9)  # the camera saw the drop but nobody near
    assert ledger.record_line_crossing(world.a, "exit", "outbound", clock.now).escalation is None


# ----------------------------------------------------------------- the sweep


def test_old_pending_units_are_sent_to_review_by_the_sweep(
    ledger, world, pick, clock, store, entry_state
):
    old = pick(world.lane_lays, 10, 8)  # no candidates, so no exit review is possible
    clock.advance(minutes=200)
    recent = pick(world.lane_choc, 5, 4)
    clock.advance(minutes=41)  # the lays event is now 241 minutes old, the chocolate 41
    cases = ledger.sweep_stale(store)
    assert len(cases) == 1 and cases[0].entry_ids == old.entry_ids
    assert all(entry_state(e) == "OpenCase" for e in old.entry_ids)
    assert entry_state(recent.entry_ids[0]) == "Pending"
    assert "review needed" in cases[0].reason


def test_sweeping_twice_changes_nothing_the_second_time(ledger, world, pick, clock, store):
    pick(world.lane_lays, 10, 9)
    clock.advance(minutes=300)
    assert len(ledger.sweep_stale(store)) == 1
    assert ledger.sweep_stale(store) == []


def test_each_old_event_gets_its_own_case(ledger, world, pick, clock, store):
    pick(world.lane_lays, 10, 9)
    pick(world.lane_choc, 5, 4)
    clock.advance(minutes=300)
    cases = ledger.sweep_stale(store)
    assert len(cases) == 2 and cases[0].case_id != cases[1].case_id


# ------------------------------------------------- the best-ranked unit is cleared first


def test_bill_clears_the_unit_the_payer_most_likely_took_not_just_the_oldest(
    ledger, world, pick, bill, entry_state
):
    # Older unit: the camera was sure it was b's.  Newer unit: the camera was sure it was a's.
    older = pick(world.lane_lays, 10, 9, (world.b, 0.9), (world.a, 0.2))
    newer = pick(world.lane_lays, 9, 8, (world.a, 0.9), (world.b, 0.2))
    bill([(world.lays.sku_id, 1)], tracks=[world.a])
    assert entry_state(newer.entry_ids[0]) == "Cleared"
    assert entry_state(older.entry_ids[0]) == "Pending"  # b's unit stays open


def test_return_by_a_person_picks_that_persons_best_ranked_unit(ledger, world, pick, entry_state):
    older = pick(world.lane_lays, 10, 9, (world.b, 0.9), (world.a, 0.2))
    newer = pick(world.lane_lays, 9, 8, (world.a, 0.9), (world.b, 0.2))
    ledger.record_return(world.lane_lays, 1, track_id=world.a)
    assert entry_state(newer.entry_ids[0]) == "Returned"
    assert entry_state(older.entry_ids[0]) == "Pending"
