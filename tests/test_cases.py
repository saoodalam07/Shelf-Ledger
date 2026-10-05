"""Review cases: what a reviewer sees, who may act, and the three ways a case ends."""

import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from types import SimpleNamespace

import pytest

from shelfledger.cases import (
    BillDoesNotCover,
    CaseService,
    CaseState,
    InvalidCaseChange,
    InvalidDecision,
    Outcome,
    UnknownCase,
)
from shelfledger.identity import PermissionDenied, connect_with
from shelfledger.ledger import Candidate


@pytest.fixture
def cases(app_url, service, clock) -> CaseService:
    return CaseService(connect_with(app_url), service, clock=clock)


@pytest.fixture
def reviewer(make_user, login):
    return login(make_user("reviewer")).actor


@pytest.fixture
def manager(make_user, login):
    return login(make_user("manager")).actor


@pytest.fixture
def flag(ledger, clock, make_sku, make_lane, make_track, store):
    """A person takes `units` of a product and leaves without paying: a case opens."""

    def _flag(units=1, opening=10, name="Lays Masala 30g", others=()):
        sku = make_sku(name)
        lane = make_lane(sku, opening=opening)
        track = make_track()
        ledger.ingest_shelf_event(
            lane,
            ts=clock.now,
            count_before=opening,
            count_after=opening,
            confidence=0.9,
            source="simulator",
        )  # the opening count
        clock.advance(seconds=60)
        ledger.ingest_shelf_event(
            lane,
            ts=clock.now,
            count_before=opening,
            count_after=opening - units,
            confidence=0.9,
            source="simulator",
            candidates=[Candidate(track, 0.9), *[Candidate(t, s) for t, s in others]],
        )
        picked_at = clock.now
        clock.advance(seconds=45)
        crossing = ledger.record_line_crossing(track, "exit", "outbound", clock.now)
        for other, _ in others:  # a tie waits until every tied person has left
            if crossing.escalation is None:
                crossing = ledger.record_line_crossing(other, "exit", "outbound", clock.now)
        return SimpleNamespace(
            case_id=crossing.escalation.case_id,
            entry_ids=crossing.escalation.entry_ids,
            sku=sku,
            lane=lane,
            track=track,
            picked_at=picked_at,
            exit_at=clock.now,
        )

    return _flag


def _bill(ledger, store, clock, sku, qty, tracks=None):
    return ledger.record_pos_bill(
        store_id=store,
        counter_id="c1",
        billed_at=clock.now,
        lines=[(sku.sku_id, qty)],
        track_ids=tracks,
    )


def _entry_states(db_value, case_id):
    return db_value(
        "SELECT json_agg(state ORDER BY entry_id) FROM ledger_entry WHERE case_id = %s", case_id
    )


# ------------------------------------------------- the case is born with its evidence


def test_an_exit_case_records_store_source_and_alert_time(flag, db_value, store, clock):
    c = flag(2)
    assert db_value("SELECT store_id FROM case_record WHERE case_id = %s", c.case_id) == store
    assert db_value("SELECT source FROM case_record WHERE case_id = %s", c.case_id) == "exit"
    assert db_value("SELECT exit_at FROM case_record WHERE case_id = %s", c.case_id) == c.exit_at
    assert db_value("SELECT created_at FROM case_record WHERE case_id = %s", c.case_id) == clock.now


def test_a_case_comes_with_a_pickup_clip_and_an_exit_clip_with_times(flag, owner_url):
    import psycopg

    c = flag(1)
    with psycopg.connect(owner_url) as conn:
        rows = conn.execute(
            "SELECT kind, lane_id, clip_ref, clip_start, clip_end, retain_until, created_at "
            "FROM evidence WHERE case_id = %s ORDER BY kind",
            (c.case_id,),
        ).fetchall()
    exit_clip, pickup = rows
    assert exit_clip[0] == "exit" and exit_clip[1] is None and exit_clip[2] == "line:exit"
    assert exit_clip[3] == c.exit_at - timedelta(seconds=30)
    assert exit_clip[4] == c.exit_at + timedelta(seconds=30)
    assert pickup[0] == "pickup" and pickup[1] == c.lane and pickup[2] == f"lane:{c.lane}"
    assert pickup[3] == c.picked_at - timedelta(seconds=30)
    assert pickup[4] == c.picked_at + timedelta(seconds=30)
    assert pickup[5] == pickup[6] + timedelta(days=30)  # every clip expires


def test_units_picked_at_different_moments_get_a_clip_each(
    ledger, clock, make_sku, make_lane, make_track, db_value
):
    sku = make_sku()
    lane = make_lane(sku, opening=10)
    track = make_track()
    for before, after in ((10, 9), (9, 8)):
        clock.advance(seconds=100)
        ledger.ingest_shelf_event(
            lane,
            ts=clock.now,
            count_before=before,
            count_after=after,
            confidence=0.9,
            source="simulator",
            candidates=[Candidate(track, 0.9)],
        )
    clock.advance(seconds=10)
    case = ledger.record_line_crossing(track, "exit", "outbound", clock.now).escalation
    assert (
        db_value(
            "SELECT count(*) FROM evidence WHERE case_id = %s AND kind = 'pickup'", case.case_id
        )
        == 2
    )


def test_a_sweep_case_has_pickup_clips_but_no_exit_clip(
    ledger, clock, store, make_sku, make_lane, make_track, db_value
):
    sku = make_sku()
    lane = make_lane(sku, opening=5)
    ledger.ingest_shelf_event(
        lane,
        ts=clock.now,
        count_before=5,
        count_after=4,
        confidence=0.9,
        source="simulator",
        candidates=[Candidate(make_track(), 0.9)],
    )
    clock.advance(minutes=241)
    (case,) = ledger.sweep_stale(store)
    assert db_value("SELECT source FROM case_record WHERE case_id = %s", case.case_id) == "sweep"
    assert db_value("SELECT exit_at FROM case_record WHERE case_id = %s", case.case_id) is None
    kinds = db_value("SELECT array_agg(kind) FROM evidence WHERE case_id = %s", case.case_id)
    assert kinds == ["pickup"]


def test_clip_length_and_keeping_time_are_settings(
    app_url, service, clock, make_sku, make_lane, make_track, db_value
):
    from shelfledger.ledger import LedgerService, LedgerSettings

    ledger = LedgerService(
        connect_with(app_url),
        service,
        clock=clock,
        settings=LedgerSettings(clip_seconds_before=10, clip_seconds_after=5, evidence_days=7),
    )
    sku = make_sku()
    lane = make_lane(sku, opening=3)
    track = ledger.open_track(
        db_value("SELECT store_id FROM lane WHERE lane_id = %s", lane), clock.now
    )
    ledger.ingest_shelf_event(
        lane,
        ts=clock.now,
        count_before=3,
        count_after=2,
        confidence=0.9,
        source="simulator",
        candidates=[Candidate(track, 0.9)],
    )
    case = ledger.record_line_crossing(track, "exit", "outbound", clock.now).escalation
    row = db_value(
        "SELECT clip_end - clip_start FROM evidence WHERE case_id = %s AND kind = 'pickup'",
        case.case_id,
    )
    assert row == timedelta(seconds=15)
    assert db_value(
        "SELECT retain_until - created_at FROM evidence WHERE case_id = %s LIMIT 1", case.case_id
    ) == timedelta(days=7)


@pytest.mark.parametrize(
    "name", ["clip_seconds_before", "clip_seconds_after", "max_pending_minutes"]
)
def test_settings_must_be_positive(name):
    from shelfledger.ledger import LedgerSettings

    with pytest.raises(ValueError):
        LedgerSettings(**{name: 0})


@pytest.mark.parametrize("days", [0, 4000])
def test_evidence_days_must_be_sensible(days):
    from shelfledger.ledger import LedgerSettings

    with pytest.raises(ValueError):
        LedgerSettings(evidence_days=days)


# --------------------------------------------- paying after the check closes the case


def test_a_flagged_person_who_pays_closes_the_case_by_itself(
    ledger, flag, store, clock, db_value, audit_rows
):
    c = flag(2)
    result = _bill(ledger, store, clock, c.sku, 2, [c.track])
    assert result.cleared == 2 and result.shortfall == 0
    assert _entry_states(db_value, c.case_id) == ["Cleared", "Cleared"]
    assert db_value("SELECT state FROM case_record WHERE case_id = %s", c.case_id) == "Closed"
    assert (
        db_value("SELECT outcome FROM case_record WHERE case_id = %s", c.case_id)
        == "paid_after_check"
    )
    assert db_value("SELECT closed_at FROM case_record WHERE case_id = %s", c.case_id) == clock.now
    assert audit_rows(action="case.closed", object_like=f"case_record:{c.case_id}")


def test_paying_for_only_some_units_leaves_the_case_open_for_the_rest(
    ledger, flag, store, clock, db_value
):
    c = flag(3)
    _bill(ledger, store, clock, c.sku, 1, [c.track])
    assert sorted(_entry_states(db_value, c.case_id)) == ["Cleared", "OpenCase", "OpenCase"]
    assert db_value("SELECT state FROM case_record WHERE case_id = %s", c.case_id) == "Open"


def test_a_strangers_bill_cannot_close_somebody_elses_case(
    ledger, flag, make_track, store, clock, db_value
):
    other = make_track()
    c = flag(1, others=[(other, 0.2)])  # the camera was far surer about the first person
    result = _bill(ledger, store, clock, c.sku, 1, [other])
    assert result.cleared == 0 and result.shortfall == 1
    assert _entry_states(db_value, c.case_id) == ["OpenCase"]
    assert db_value("SELECT state FROM case_record WHERE case_id = %s", c.case_id) == "Open"


def test_a_case_that_is_in_review_also_closes_when_the_person_pays(
    ledger, cases, reviewer, flag, store, clock, db_value
):
    c = flag(1)
    cases.start_review(reviewer, c.case_id)
    _bill(ledger, store, clock, c.sku, 1, [c.track])
    assert db_value("SELECT state FROM case_record WHERE case_id = %s", c.case_id) == "Closed"


def test_a_closed_case_is_not_touched_by_later_bills(ledger, flag, store, clock, db_value):
    c = flag(1)
    _bill(ledger, store, clock, c.sku, 1, [c.track])
    again = _bill(ledger, store, clock, c.sku, 1, [c.track])
    assert again.cleared == 0 and again.shortfall == 1


# ---------------------------------------------------------------- who may do what


def test_only_reviewers_and_managers_can_see_cases(
    cases, flag, store, make_user, login, reviewer, manager
):
    c = flag()
    assert cases.get_case(reviewer, c.case_id).summary.case_id == c.case_id
    assert cases.get_case(manager, c.case_id).summary.case_id == c.case_id
    for role in ("cashier", "floor_staff", "admin", "ml_engineer"):
        actor = login(make_user(role)).actor
        with pytest.raises(PermissionDenied):
            cases.get_case(actor, c.case_id)
        with pytest.raises(PermissionDenied):
            cases.list_cases(actor, store)
        with pytest.raises(PermissionDenied):
            cases.start_review(actor, c.case_id)


def test_a_reviewer_of_another_store_sees_nothing(cases, flag, make_user, login):
    c = flag()
    stranger = login(make_user("reviewer", store_id=f"other-{uuid.uuid4().hex[:6]}")).actor
    with pytest.raises(PermissionDenied):
        cases.get_case(stranger, c.case_id)
    with pytest.raises(PermissionDenied):
        cases.start_review(stranger, c.case_id)
    with pytest.raises(PermissionDenied):
        cases.resolve(stranger, c.case_id, Outcome.FALSE_ALARM, "not mine")


def test_a_stranger_cannot_tell_a_missing_case_from_a_real_one(cases, make_user, login):
    cashier = login(make_user("cashier")).actor
    with pytest.raises(PermissionDenied):
        cases.get_case(cashier, uuid.uuid4())


def test_an_unknown_case_is_reported_to_those_who_may_look(cases, reviewer):
    with pytest.raises(UnknownCase):
        cases.get_case(reviewer, uuid.uuid4())
    with pytest.raises(UnknownCase):
        cases.start_review(reviewer, uuid.uuid4())
    with pytest.raises(UnknownCase):
        cases.resolve(reviewer, uuid.uuid4(), Outcome.FALSE_ALARM, "no such case")


def test_refusals_are_audited(cases, flag, make_user, login, audit_rows):
    c = flag()
    cashier = make_user("cashier")
    with pytest.raises(PermissionDenied):
        cases.get_case(login(cashier).actor, c.case_id)
    assert audit_rows(user_id=cashier.user_id, action="permission.denied")


# --------------------------------------------------------------- what is shown


def test_the_case_shows_what_when_where_and_which_camera_minutes(cases, reviewer, flag, store):
    c = flag(2, name="Dairy Milk")
    detail = cases.get_case(reviewer, c.case_id)
    assert detail.summary.state is CaseState.OPEN and detail.summary.source == "exit"
    assert detail.summary.items == (("Dairy Milk", 2),) and detail.summary.units_open == 2
    assert detail.summary.exit_at == c.exit_at and detail.summary.store_id == store
    (pick,) = detail.pickups
    assert pick.product == "Dairy Milk" and pick.units == 2 and pick.at == c.picked_at
    assert pick.state == "OpenCase" and pick.rack_id
    kinds = {clip.kind: clip for clip in detail.clips}
    assert kinds["pickup"].start < c.picked_at < kinds["pickup"].end
    assert kinds["pickup"].source == f"camera over rack {pick.rack_id}"
    assert kinds["exit"].source == "exit line camera"
    assert kinds["exit"].start < c.exit_at < kinds["exit"].end
    assert "review needed" in detail.reason and "check, not a finding" in detail.reason
    assert "No put-back and no wrong-rack record exists for these units." in detail.notes


def test_a_tie_is_pointed_out_and_nobody_is_named(cases, reviewer, flag, make_track):
    other = make_track()
    c = flag(1, others=[(other, 0.9)])  # same score as the first person: a true tie
    detail = cases.get_case(reviewer, c.case_id)
    assert detail.tied_candidates == 2
    assert any("could not tell 2 people apart" in note for note in detail.notes)
    shown = repr(detail)
    assert str(c.track) not in shown and str(other) not in shown  # tracks stay hidden


def test_viewing_evidence_is_audited(cases, reviewer, flag, audit_rows):
    c = flag()
    cases.get_case(reviewer, c.case_id)
    rows = audit_rows(user_id=reviewer.user_id, action="evidence.view")
    assert rows and rows[-1][1] == f"case:{c.case_id}" and "2 clip(s)" in rows[-1][2]
    assert audit_rows(user_id=reviewer.user_id, action="case.view")


def test_the_list_is_scoped_filtered_and_newest_first(
    cases, reviewer, flag, store, clock, make_user, login
):
    first = flag(1)
    clock.advance(minutes=5)
    second = flag(1)
    listing = cases.list_cases(reviewer, store)
    assert [s.case_id for s in listing] == [second.case_id, first.case_id]
    cases.start_review(reviewer, first.case_id)
    only_open = cases.list_cases(reviewer, store, states=[CaseState.OPEN])
    assert [s.case_id for s in only_open] == [second.case_id]
    stranger = login(make_user("reviewer", store_id=f"other-{uuid.uuid4().hex[:6]}")).actor
    with pytest.raises(PermissionDenied):
        cases.list_cases(stranger, store)


# ------------------------------------------------------------------ reviewing


def test_starting_a_review_takes_the_case(cases, reviewer, flag, db_value, audit_rows):
    c = flag()
    cases.start_review(reviewer, c.case_id)
    detail = cases.get_case(reviewer, c.case_id)
    assert detail.summary.state is CaseState.IN_REVIEW and detail.reviewer
    assert (
        db_value("SELECT reviewer_id FROM case_record WHERE case_id = %s", c.case_id)
        == reviewer.user_id
    )
    assert audit_rows(user_id=reviewer.user_id, action="case.review.started")


def test_a_case_cannot_be_taken_twice(cases, reviewer, manager, flag):
    c = flag()
    cases.start_review(reviewer, c.case_id)
    with pytest.raises(InvalidCaseChange, match="already reviewing"):
        cases.start_review(manager, c.case_id)


def test_two_people_taking_the_case_at_once_only_one_wins(cases, reviewer, manager, flag):
    c = flag()
    results = []

    def take(actor):
        try:
            cases.start_review(actor, c.case_id)
            results.append("ok")
        except InvalidCaseChange:
            results.append("late")

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(take, [reviewer, manager]))
    assert sorted(results) == ["late", "ok"]


def test_a_case_cannot_be_decided_before_the_review_starts(cases, reviewer, flag):
    c = flag()
    with pytest.raises(InvalidCaseChange, match="Start the review"):
        cases.resolve(reviewer, c.case_id, Outcome.FALSE_ALARM, "looked fine")


# ------------------------------------------------------------- the three endings


def test_false_alarm_returns_the_units_and_dismisses_the_case(
    cases, reviewer, flag, db_value, audit_rows
):
    c = flag(2)
    cases.start_review(reviewer, c.case_id)
    done = cases.resolve(reviewer, c.case_id, Outcome.FALSE_ALARM, "  Lays were back on the rack  ")
    assert (done.state, done.units_returned, done.units_paid, done.units_left_open) == (
        CaseState.DISMISSED,
        2,
        0,
        0,
    )
    assert _entry_states(db_value, c.case_id) == ["Returned", "Returned"]
    row = db_value(
        "SELECT json_build_array(state, outcome, decision, decided_by) FROM case_record "
        "WHERE case_id = %s",
        c.case_id,
    )
    assert row == ["Dismissed", "false_alarm", "Lays were back on the rack", str(reviewer.user_id)]
    rows = audit_rows(user_id=reviewer.user_id, action="case.resolved")
    assert rows[-1][1] == f"case:{c.case_id}" and "false_alarm: Lays were back" in rows[-1][2]


def test_a_confirmed_loss_keeps_the_units_as_explained_losses(cases, reviewer, flag, db_value):
    c = flag(2)
    cases.start_review(reviewer, c.case_id)
    done = cases.resolve(reviewer, c.case_id, Outcome.LOSS_CONFIRMED, "checked at exit, none found")
    assert (done.state, done.units_left_open) == (CaseState.CONFIRMED, 2)
    assert _entry_states(db_value, c.case_id) == ["OpenCase", "OpenCase"]
    detail = cases.get_case(reviewer, c.case_id)
    assert detail.outcome is Outcome.LOSS_CONFIRMED and detail.closed_at
    assert "thief" not in (detail.reason + (detail.decision or "")).lower()


def test_paid_after_check_with_the_right_bill_clears_the_units(
    cases, ledger, reviewer, flag, store, clock, db_value
):
    c = flag(2)
    cases.start_review(reviewer, c.case_id)
    bill = _bill(ledger, store, clock, c.sku, 2)  # counter did not link the person
    assert bill.cleared == 0
    done = cases.resolve(
        reviewer, c.case_id, Outcome.PAID_AFTER_CHECK, "paid at counter 2", bill_id=bill.bill_id
    )
    assert (done.state, done.units_paid, done.units_left_open) == (CaseState.CLOSED, 2, 0)
    assert _entry_states(db_value, c.case_id) == ["Cleared", "Cleared"]


def test_paid_after_check_needs_a_bill_that_covers_everything(
    cases, ledger, reviewer, flag, store, clock, db_value
):
    c = flag(2)
    cases.start_review(reviewer, c.case_id)
    with pytest.raises(InvalidDecision, match="Name the bill"):
        cases.resolve(reviewer, c.case_id, Outcome.PAID_AFTER_CHECK, "paid")
    small = _bill(ledger, store, clock, c.sku, 1)
    with pytest.raises(BillDoesNotCover):
        cases.resolve(
            reviewer, c.case_id, Outcome.PAID_AFTER_CHECK, "paid one", bill_id=small.bill_id
        )
    assert _entry_states(db_value, c.case_id) == ["OpenCase", "OpenCase"]  # nothing changed
    assert db_value("SELECT state FROM case_record WHERE case_id = %s", c.case_id) == "InReview"


def test_a_bill_for_another_product_does_not_pay_this_case(
    cases, ledger, reviewer, flag, make_sku, store, clock
):
    c = flag(1)
    cases.start_review(reviewer, c.case_id)
    elsewhere = _bill(ledger, store, clock, make_sku("Soap"), 1)
    with pytest.raises(BillDoesNotCover):
        cases.resolve(
            reviewer, c.case_id, Outcome.PAID_AFTER_CHECK, "paid", bill_id=elsewhere.bill_id
        )


def test_a_bill_from_another_store_or_nowhere_is_refused(
    cases, ledger, reviewer, flag, clock, make_sku
):
    c = flag(1)
    cases.start_review(reviewer, c.case_id)
    sku = make_sku()
    foreign = ledger.record_pos_bill(
        store_id=f"other-{uuid.uuid4().hex[:6]}",
        counter_id="c9",
        billed_at=clock.now,
        lines=[(sku.sku_id, 1)],
    )
    for bill_id in (foreign.bill_id, uuid.uuid4()):
        with pytest.raises(InvalidDecision, match="does not exist in this store"):
            cases.resolve(reviewer, c.case_id, Outcome.PAID_AFTER_CHECK, "paid", bill_id=bill_id)


def test_one_bill_cannot_pay_for_two_cases(cases, ledger, reviewer, flag, store, clock, make_sku):
    sku = make_sku("Shared product")
    a = flag(1)
    b = flag(1)
    # both cases are about different products; point both at a bill for the first one's product
    bill = _bill(ledger, store, clock, a.sku, 1)
    cases.start_review(reviewer, a.case_id)
    cases.start_review(reviewer, b.case_id)
    cases.resolve(reviewer, a.case_id, Outcome.PAID_AFTER_CHECK, "paid", bill_id=bill.bill_id)
    with pytest.raises(BillDoesNotCover):
        cases.resolve(reviewer, b.case_id, Outcome.PAID_AFTER_CHECK, "paid", bill_id=bill.bill_id)
    assert sku  # (kept for readability of the setup above)


def test_the_same_bill_cannot_pay_the_same_units_twice(
    cases, ledger, reviewer, flag, store, clock, make_lane, make_track, db_value
):
    c = flag(1)
    second_track = make_track()
    clock.advance(seconds=5)
    ledger.ingest_shelf_event(
        c.lane,
        ts=clock.now,
        count_before=9,
        count_after=8,
        confidence=0.9,
        source="simulator",
        candidates=[Candidate(second_track, 0.9)],
    )
    clock.advance(seconds=5)
    second = ledger.record_line_crossing(second_track, "exit", "outbound", clock.now).escalation
    bill = _bill(ledger, store, clock, c.sku, 1)  # pays for one unit only
    for case_id in (c.case_id, second.case_id):
        cases.start_review(reviewer, case_id)
    cases.resolve(reviewer, c.case_id, Outcome.PAID_AFTER_CHECK, "paid", bill_id=bill.bill_id)
    with pytest.raises(BillDoesNotCover):
        cases.resolve(
            reviewer, second.case_id, Outcome.PAID_AFTER_CHECK, "paid", bill_id=bill.bill_id
        )


@pytest.mark.parametrize("reason", ["", "   ", "ab", "x" * 501])
def test_a_decision_needs_a_proper_reason(cases, reviewer, flag, reason):
    c = flag()
    cases.start_review(reviewer, c.case_id)
    with pytest.raises(InvalidDecision, match="reason"):
        cases.resolve(reviewer, c.case_id, Outcome.FALSE_ALARM, reason)


def test_an_unknown_outcome_is_refused(cases, reviewer, flag):
    c = flag()
    cases.start_review(reviewer, c.case_id)
    with pytest.raises(InvalidDecision, match="Unknown outcome"):
        cases.resolve(reviewer, c.case_id, "guilty", "he did it")


def test_cashiers_and_floor_staff_cannot_decide(cases, reviewer, flag, make_user, login):
    c = flag()
    cases.start_review(reviewer, c.case_id)
    for role in ("cashier", "floor_staff"):
        with pytest.raises(PermissionDenied):
            cases.resolve(login(make_user(role)).actor, c.case_id, Outcome.FALSE_ALARM, "mine")


def test_a_closed_case_cannot_be_decided_again(cases, reviewer, flag):
    c = flag()
    cases.start_review(reviewer, c.case_id)
    cases.resolve(reviewer, c.case_id, Outcome.FALSE_ALARM, "back on the rack")
    with pytest.raises(InvalidCaseChange, match="already closed"):
        cases.resolve(reviewer, c.case_id, Outcome.LOSS_CONFIRMED, "changed my mind")
    with pytest.raises(InvalidCaseChange, match="already closed"):
        cases.start_review(reviewer, c.case_id)


def test_two_decisions_at_once_only_one_counts(cases, reviewer, manager, flag):
    c = flag()
    cases.start_review(reviewer, c.case_id)
    results = []

    def decide(args):
        actor, outcome = args
        try:
            cases.resolve(actor, c.case_id, outcome, "decided")
            results.append(outcome)
        except InvalidCaseChange:
            results.append("late")

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(decide, [(reviewer, Outcome.FALSE_ALARM), (manager, Outcome.LOSS_CONFIRMED)]))
    assert results.count("late") == 1 and len(results) == 2


# ------------------------------------------------------------ effect on the stock check


def test_finding_the_product_on_the_rack_makes_the_audit_agree_again(
    ledger, cases, reviewer, flag, store, clock
):
    c = flag(1, opening=10)
    ledger.ingest_shelf_event(  # staff find it on the rack: the camera count rises again
        c.lane,
        ts=clock.now,
        count_before=9,
        count_after=10,
        confidence=0.9,
        source="simulator",
    )
    before = {line.sku_id: line for line in ledger.run_daily_audit(store).lines}[c.sku.sku_id]
    assert before.status == "mismatch"  # a case is open, but nothing is missing any more
    cases.start_review(reviewer, c.case_id)
    cases.resolve(reviewer, c.case_id, Outcome.FALSE_ALARM, "found on the rack")
    after = {line.sku_id: line for line in ledger.run_daily_audit(store).lines}[c.sku.sku_id]
    assert after.status == "ok"


def test_a_confirmed_loss_keeps_the_audit_explained(ledger, cases, reviewer, flag, store):
    c = flag(1, opening=10)
    cases.start_review(reviewer, c.case_id)
    cases.resolve(reviewer, c.case_id, Outcome.LOSS_CONFIRMED, "not found at exit")
    line = {x.sku_id: x for x in ledger.run_daily_audit(store).lines}[c.sku.sku_id]
    assert line.status == "explained" and line.unexplained == 0


# ------------------------------------------------------------------ evidence expiry


def test_expired_clips_are_removed_and_the_rest_stay(cases, clock, flag, db_value, audit_rows):
    # purging is store-wide and other tests keep clips too, so only this case's clips are judged
    c = flag()
    clips = "SELECT count(*) FROM evidence WHERE case_id = %s"
    cases.purge_expired_evidence()
    assert db_value(clips, c.case_id) == 2
    clock.advance(days=29)
    cases.purge_expired_evidence()
    assert db_value(clips, c.case_id) == 2
    clock.advance(days=2)
    assert cases.purge_expired_evidence() >= 2
    assert db_value(clips, c.case_id) == 0
    assert db_value("SELECT count(*) FROM case_record WHERE case_id = %s", c.case_id) == 1
    assert audit_rows(action="evidence.purged")


def test_a_case_without_clips_still_shows_with_a_note_free_clip_list(cases, reviewer, clock, flag):
    c = flag()
    clock.advance(days=40)
    cases.purge_expired_evidence()
    assert cases.get_case(reviewer, c.case_id).clips == ()


# ------------------------------- a payer settles their own flagged units before anything else


def test_a_flagged_person_who_pays_settles_their_own_case_not_someone_elses_pending_unit(
    ledger, clock, store, make_sku, make_lane, make_track, db_value
):
    sku = make_sku()
    lane = make_lane(sku, opening=10)
    thief, shopper = make_track(), make_track()
    ledger.ingest_shelf_event(  # the shopper's unit: the thief only happens to stand nearby
        lane,
        ts=clock.now,
        count_before=10,
        count_after=9,
        confidence=0.9,
        source="simulator",
        candidates=[Candidate(shopper, 0.9), Candidate(thief, 0.3)],
    )
    clock.advance(seconds=10)
    ledger.ingest_shelf_event(  # the thief's own unit
        lane,
        ts=clock.now,
        count_before=9,
        count_after=8,
        confidence=0.9,
        source="simulator",
        candidates=[Candidate(thief, 0.9)],
    )
    clock.advance(seconds=10)
    case = ledger.record_line_crossing(thief, "exit", "outbound", clock.now).escalation
    assert dict(case.items) == {sku.name: 1}  # only the thief's own unit is flagged
    _bill(ledger, store, clock, sku, 1, [thief])
    assert _entry_states(db_value, case.case_id) == ["Cleared"]
    pending = db_value(
        "SELECT count(*) FROM ledger_entry e JOIN shelf_event s ON s.event_id = e.event_id "
        "WHERE s.lane_id = %s AND e.state = 'Pending'",
        lane,
    )
    assert pending == 1  # the shopper's unit is still waiting for the shopper
