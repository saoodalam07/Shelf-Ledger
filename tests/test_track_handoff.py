"""Track handoff: the tracker lost a person and found them again."""

import uuid
from types import SimpleNamespace

import psycopg
import pytest
from alembic import command
from psycopg import errors

from shelfledger.ledger import Candidate, InvalidEvent, UnknownReference


@pytest.fixture
def shop(ledger, make_sku, make_lane, make_track):
    lays = make_sku("Lays Masala 30g")
    return SimpleNamespace(
        lane=make_lane(lays, opening=10),
        a=make_track(),
        a2=make_track(),
        a3=make_track(),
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
            candidates=[Candidate(track, score) for track, score in who],
        )

    return _take


# ------------------------------------------------------------ what it does at the exit


def test_without_a_handoff_a_unit_taken_on_a_lost_track_is_never_reviewed(
    shop, take, ledger, clock
):
    take(shop.lane, 10, 9, (shop.a, 0.9))
    # the tracker lost the person and the new track walks out
    assert ledger.record_line_crossing(shop.a2, "exit", "outbound", clock.now).escalation is None


def test_with_a_handoff_the_exit_reviews_units_taken_before_the_track_was_lost(
    shop, take, ledger, clock, entry_state
):
    event = take(shop.lane, 10, 9, (shop.a, 0.9))
    ledger.hand_off(shop.a, shop.a2, clock.now)
    review = ledger.record_line_crossing(shop.a2, "exit", "outbound", clock.now).escalation
    assert review is not None and review.entry_ids == event.entry_ids
    assert entry_state(event.entry_ids[0]) == "OpenCase"
    assert "review needed" in review.reason


def test_a_chain_of_handoffs_reaches_back_to_the_first_track(shop, take, ledger, clock):
    event = take(shop.lane, 10, 9, (shop.a, 0.9))
    ledger.hand_off(shop.a, shop.a2, clock.now)
    ledger.hand_off(shop.a2, shop.a3, clock.now)
    review = ledger.record_line_crossing(shop.a3, "exit", "outbound", clock.now).escalation
    assert review is not None and review.entry_ids == event.entry_ids


def test_units_taken_on_both_tracks_are_reviewed_together(shop, take, ledger, clock):
    first = take(shop.lane, 10, 9, (shop.a, 0.9))
    ledger.hand_off(shop.a, shop.a2, clock.now)
    second = take(shop.lane, 9, 8, (shop.a2, 0.9))
    review = ledger.record_line_crossing(shop.a2, "exit", "outbound", clock.now).escalation
    assert review is not None
    assert set(review.entry_ids) == {*first.entry_ids, *second.entry_ids}


def test_a_handoff_does_not_pull_in_someone_elses_units(shop, take, ledger, clock):
    take(shop.lane, 10, 9, (shop.b, 0.9))
    ledger.hand_off(shop.a, shop.a2, clock.now)
    assert ledger.record_line_crossing(shop.a2, "exit", "outbound", clock.now).escalation is None


def test_a_unit_shared_with_another_person_still_waits_for_them(shop, take, ledger, clock):
    take(shop.lane, 10, 9, (shop.a, 0.8), (shop.b, 0.8))  # a tie
    ledger.hand_off(shop.a, shop.a2, clock.now)
    # b is still inside, so nobody is flagged yet
    assert ledger.record_line_crossing(shop.a2, "exit", "outbound", clock.now).escalation is None


def test_two_tracks_of_the_same_person_tied_for_a_unit_do_not_block_the_review(
    shop, take, ledger, clock
):
    take(shop.lane, 10, 9, (shop.a, 0.8), (shop.a2, 0.8))
    ledger.hand_off(shop.a, shop.a2, clock.now)
    review = ledger.record_line_crossing(shop.a2, "exit", "outbound", clock.now).escalation
    assert review is not None


def test_the_cart_witness_counts_units_taken_on_earlier_tracks(
    shop, take, ledger, clock, app_conn, store
):
    take(shop.lane, 10, 9, (shop.a, 0.9))
    before = ledger.units_held_by(app_conn, store, [shop.a2])
    ledger.hand_off(shop.a, shop.a2, clock.now)
    after = ledger.units_held_by(app_conn, store, [shop.a2])
    assert sum(before.values()) == 0 and sum(after.values()) == 1


# ------------------------------------------------------------------------- the rules


def test_a_track_cannot_continue_itself(shop, ledger, clock):
    with pytest.raises(InvalidEvent, match="itself"):
        ledger.hand_off(shop.a, shop.a, clock.now)


def test_an_unknown_track_is_refused(shop, ledger, clock):
    with pytest.raises(UnknownReference):
        ledger.hand_off(shop.a, uuid.uuid4(), clock.now)


def test_a_track_continues_into_only_one_other(shop, ledger, clock):
    ledger.hand_off(shop.a, shop.a2, clock.now)
    with pytest.raises(InvalidEvent):
        ledger.hand_off(shop.a, shop.a3, clock.now)


def test_a_track_continues_only_one_other(shop, ledger, clock):
    ledger.hand_off(shop.a, shop.a3, clock.now)
    with pytest.raises(InvalidEvent):
        ledger.hand_off(shop.a2, shop.a3, clock.now)


def test_a_chain_cannot_loop(shop, ledger, clock):
    ledger.hand_off(shop.a, shop.a2, clock.now)
    with pytest.raises(InvalidEvent, match="loop"):
        ledger.hand_off(shop.a2, shop.a, clock.now)


def test_tracks_of_two_stores_cannot_be_linked(shop, ledger, clock):
    elsewhere = ledger.open_track("another-store", clock.now)
    with pytest.raises(InvalidEvent, match="one store"):
        ledger.hand_off(shop.a, elsewhere, clock.now)


def test_a_person_who_left_does_not_continue(shop, ledger, clock):
    ledger.record_line_crossing(shop.a, "exit", "outbound", clock.now)
    with pytest.raises(InvalidEvent, match="left the shop"):
        ledger.hand_off(shop.a, shop.a2, clock.now)


def test_a_newer_track_cannot_be_continued_by_an_older_one(ledger, clock, store):
    older = ledger.open_track(store, clock.now)
    clock.advance(seconds=30)
    newer = ledger.open_track(store, clock.now)
    with pytest.raises(InvalidEvent, match="back in time"):
        ledger.hand_off(newer, older, clock.now)


# ------------------------------------------------------------------------ the database


def test_the_app_can_add_and_read_but_never_change_or_delete(shop, ledger, clock, app_conn):
    ledger.hand_off(shop.a, shop.a2, clock.now)
    assert app_conn.execute("SELECT count(*) FROM track_handoff").fetchone()[0] >= 1
    with pytest.raises(errors.InsufficientPrivilege):
        app_conn.execute("UPDATE track_handoff SET linked_at = now()")
    app_conn.rollback()
    with pytest.raises(errors.InsufficientPrivilege):
        app_conn.execute("DELETE FROM track_handoff")


def test_even_the_owner_cannot_change_a_handoff(shop, ledger, clock, owner_conn):
    ledger.hand_off(shop.a, shop.a2, clock.now)
    with pytest.raises(errors.RestrictViolation):
        owner_conn.execute(
            "UPDATE track_handoff SET new_track_id = %s WHERE old_track_id = %s",
            (shop.a3, shop.a),
        )
    owner_conn.rollback()
    with pytest.raises(errors.RestrictViolation):
        owner_conn.execute("DELETE FROM track_handoff WHERE old_track_id = %s", (shop.a,))


def test_the_database_refuses_a_link_to_the_same_track(shop, owner_conn):
    with pytest.raises(errors.CheckViolation):
        owner_conn.execute(
            "INSERT INTO track_handoff (old_track_id, new_track_id, linked_at) "
            "VALUES (%s, %s, now())",
            (shop.a, shop.a),
        )


def test_the_database_refuses_a_loop_even_through_a_long_chain(shop, ledger, clock, owner_conn):
    ledger.hand_off(shop.a, shop.a2, clock.now)
    ledger.hand_off(shop.a2, shop.a3, clock.now)
    with pytest.raises(errors.CheckViolation, match="loop"):
        owner_conn.execute(
            "INSERT INTO track_handoff (old_track_id, new_track_id, linked_at) "
            "VALUES (%s, %s, now())",
            (shop.a3, shop.a),
        )


def test_purging_a_track_takes_its_handoff_with_it(shop, ledger, clock, owner_conn):
    ledger.hand_off(shop.a, shop.a2, clock.now)
    owner_conn.execute("DELETE FROM person_track WHERE track_id = %s", (shop.a,))
    left = owner_conn.execute(
        "SELECT count(*) FROM track_handoff WHERE old_track_id = %s OR new_track_id = %s",
        (shop.a, shop.a),
    ).fetchone()[0]
    assert left == 0


def test_a_handoff_holds_nothing_about_a_person(owner_conn):
    columns = {
        r[0]
        for r in owner_conn.execute(
            "SELECT column_name FROM information_schema.columns WHERE table_name = 'track_handoff'"
        )
    }
    assert columns == {"old_track_id", "new_track_id", "linked_at"}


def test_downgrade_to_0006_and_back(alembic_cfg, owner_url):
    command.downgrade(alembic_cfg, "0006")
    with psycopg.connect(owner_url) as conn:
        assert conn.execute("SELECT to_regclass('track_handoff')").fetchone() == (None,)
        assert conn.execute(
            "SELECT count(*) FROM pg_proc WHERE proname = 'track_handoff_guard'"
        ).fetchone() == (0,)
    command.upgrade(alembic_cfg, "head")
    with psycopg.connect(owner_url) as conn:
        assert conn.execute("SELECT to_regclass('track_handoff')").fetchone() != (None,)


# ------------------------------------------------------------------------- the bill


def test_a_bill_for_the_new_track_also_clears_units_taken_on_the_lost_one(
    shop, take, ledger, clock, entry_state, store
):
    event = take(shop.lane, 10, 9, (shop.a, 0.9))
    ledger.hand_off(shop.a, shop.a2, clock.now)
    sku = ledger_sku(ledger, shop.lane)
    result = ledger.record_pos_bill(
        store_id=store,
        counter_id="C1",
        billed_at=clock.now,
        lines=[(sku, 1)],
        track_ids=[shop.a2],
    )
    assert result.cleared == 1 and entry_state(event.entry_ids[0]) == "Cleared"
    assert ledger.record_line_crossing(shop.a2, "exit", "outbound", clock.now).escalation is None


def test_without_a_handoff_a_bill_for_the_new_track_clears_nothing(
    shop, take, ledger, clock, entry_state, store
):
    event = take(shop.lane, 10, 9, (shop.a, 0.9))
    sku = ledger_sku(ledger, shop.lane)
    result = ledger.record_pos_bill(
        store_id=store,
        counter_id="C1",
        billed_at=clock.now,
        lines=[(sku, 1)],
        track_ids=[shop.a2],
    )
    assert result.cleared == 0 and entry_state(event.entry_ids[0]) == "Pending"


# ------------------------------------------------------- put-backs and wrong racks


def test_a_put_back_by_the_new_track_returns_a_unit_taken_on_the_lost_one(
    shop, take, ledger, clock, entry_state
):
    event = take(shop.lane, 10, 9, (shop.a, 0.9))
    ledger.hand_off(shop.a, shop.a2, clock.now)
    assert ledger.record_return(shop.lane, 1, track_id=shop.a2) == list(event.entry_ids)
    assert entry_state(event.entry_ids[0]) == "Returned"
    assert ledger.record_line_crossing(shop.a2, "exit", "outbound", clock.now).escalation is None


def test_without_a_handoff_the_new_track_cannot_return_the_lost_ones_unit(
    shop, take, ledger, entry_state
):
    event = take(shop.lane, 10, 9, (shop.a, 0.9))
    assert ledger.record_return(shop.lane, 1, track_id=shop.a2) == []
    assert entry_state(event.entry_ids[0]) == "Pending"


def test_the_rack_count_and_the_camera_still_settle_one_unit_once_across_tracks(
    shop, take, ledger, clock, entry_state
):
    event = take(shop.lane, 10, 9, (shop.a, 0.9))
    ledger.hand_off(shop.a, shop.a2, clock.now)
    back = take(shop.lane, 9, 10, (shop.a2, 0.9))  # the count rises: unit returned
    assert back.returned_entry_ids == event.entry_ids
    # the camera then reports the same put-back for the visit: no second unit is touched
    assert ledger.record_return(shop.lane, 1, track_id=shop.a2) == list(event.entry_ids)
    assert entry_state(event.entry_ids[0]) == "Returned"


def test_a_unit_found_on_the_wrong_rack_is_matched_through_the_handoff(
    shop, take, ledger, clock, entry_state, store, make_sku, make_lane
):
    event = take(shop.lane, 10, 9, (shop.a, 0.9))
    ledger.hand_off(shop.a, shop.a2, clock.now)
    wrong = make_lane(make_sku("Dairy Milk"), opening=5)
    sku = ledger_sku(ledger, shop.lane)
    moved = ledger.record_misplaced(store, sku, wrong, track_id=shop.a2)
    assert moved == list(event.entry_ids) and entry_state(moved[0]) == "Misplaced"


def ledger_sku(ledger, lane):
    with ledger._connect() as conn:
        return conn.execute("SELECT sku_id FROM lane WHERE lane_id = %s", (lane,)).fetchone()[0]
