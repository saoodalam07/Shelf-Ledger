"""The daily audit: arithmetic against entries, per product, saved and summarised."""

from types import SimpleNamespace

import psycopg
import pytest

from shelfledger.ledger import Candidate


@pytest.fixture
def shop(ledger, make_user, login, make_sku, make_lane, make_track, clock, store):
    manager = login(make_user("manager")).actor
    lays = make_sku("Lays Masala 30g")
    lane = make_lane(lays, opening=0)
    ledger.receive_stock(manager, store_id=store, sku_id=lays.sku_id, quantity=1000)
    ledger.restock_lane(manager, lane, 100)
    clock.advance(seconds=1)
    ledger.ingest_shelf_event(
        lane, ts=clock.now, count_before=0, count_after=100, confidence=1, source="simulator"
    )
    return SimpleNamespace(manager=manager, lays=lays, lane=lane, a=make_track(), b=make_track())


@pytest.fixture
def take(ledger, clock):
    def _take(lane, before, after, *tracks):
        clock.advance(seconds=1)
        return ledger.ingest_shelf_event(
            lane,
            ts=clock.now,
            count_before=before,
            count_after=after,
            confidence=0.95,
            source="simulator",
            candidates=[Candidate(t, 0.9 - i * 0.1) for i, t in enumerate(tracks)],
        )

    return _take


def _line(report, sku):
    return next(line for line in report.lines if line.sku_id == sku.sku_id)


def test_everything_adds_up(ledger, shop, take, clock, store):
    take(shop.lane, 100, 70, shop.a)
    ledger.record_pos_bill(
        store_id=store,
        counter_id="c1",
        billed_at=clock.now,
        lines=[(shop.lays.sku_id, 30)],
        track_ids=[shop.a],
    )
    line = _line(ledger.run_daily_audit(store), shop.lays)
    assert (line.godown, line.shelf_expected, line.shelf_observed) == (900, 70, 70)
    assert (line.gap, line.unresolved, line.unexplained, line.status) == (0, 0, 0, "ok")


def test_units_in_trolleys_explain_the_gap(ledger, shop, take, store):
    take(shop.lane, 100, 97, shop.a)  # picked, not billed yet
    line = _line(ledger.run_daily_audit(store), shop.lays)
    assert (line.gap, line.unresolved, line.status) == (3, 3, "explained")


def test_a_return_the_camera_has_not_counted_yet_shows_as_a_mismatch(ledger, shop, take, store):
    take(shop.lane, 100, 99, shop.a)
    ledger.record_return(shop.lane, 1, track_id=shop.a)
    clock_line = _line(ledger.run_daily_audit(store), shop.lays)
    # the camera has not yet seen it back on the rack, so the shelf still looks one short
    assert (clock_line.gap, clock_line.unresolved, clock_line.status) == (1, 0, "mismatch")


def test_a_returned_unit_seen_back_on_the_rack_is_ok(ledger, shop, take, store):
    take(shop.lane, 100, 99, shop.a)
    ledger.record_return(shop.lane, 1, track_id=shop.a)
    take(shop.lane, 99, 100)  # the camera counts it back
    line = _line(ledger.run_daily_audit(store), shop.lays)
    assert (line.gap, line.unresolved, line.status) == (0, 0, "ok")


def test_a_misplaced_unit_is_explained(ledger, shop, take, make_lane, make_sku, store):
    other = make_lane(make_sku("Dairy Milk"), opening=5)
    take(shop.lane, 100, 99, shop.a)
    ledger.record_misplaced(store, shop.lays.sku_id, other, track_id=shop.a)
    line = _line(ledger.run_daily_audit(store), shop.lays)
    assert (line.gap, line.unresolved, line.status) == (1, 1, "explained")


def test_a_unit_missing_with_no_entry_is_a_mismatch(ledger, shop, clock, store, owner_url):
    clock.advance(seconds=5)
    with psycopg.connect(owner_url) as conn:  # a count that never went through the ledger
        conn.execute(
            "INSERT INTO shelf_event (lane_id, ts, count_before, count_after, confidence, source) "
            "VALUES (%s, %s, 100, 99, 0.9, 'simulator')",
            (shop.lane, clock.now),
        )
    line = _line(ledger.run_daily_audit(store), shop.lays)
    assert (line.gap, line.unresolved, line.unexplained, line.status) == (1, 0, 1, "mismatch")


def test_a_sale_nobody_could_match_is_a_mismatch(ledger, shop, take, clock, store):
    take(shop.lane, 100, 99, shop.a)
    ledger.record_pos_bill(  # sold, but no tracks were given, so the entry stayed open
        store_id=store,
        counter_id="c1",
        billed_at=clock.now,
        lines=[(shop.lays.sku_id, 1)],
    )
    line = _line(ledger.run_daily_audit(store), shop.lays)
    assert (line.gap, line.unresolved, line.unexplained, line.status) == (0, 1, -1, "mismatch")


def test_a_lane_without_a_camera_count_is_incomplete(ledger, shop, make_lane, store):
    make_lane(shop.lays, opening=5)  # a second lane nobody has counted yet
    report = ledger.run_daily_audit(store)
    line = _line(report, shop.lays)
    assert line.status == "incomplete" and line.gap is None and line.unexplained is None
    assert line in report.findings


def test_findings_list_only_what_needs_attention(ledger, shop, take, store, make_lane, make_sku):
    make_lane(make_sku("Uncounted"), opening=3)
    take(shop.lane, 100, 99, shop.a)  # explained
    report = ledger.run_daily_audit(store)
    assert {line.status for line in report.lines} == {"explained", "incomplete"}
    assert [line.status for line in report.findings] == ["incomplete"]


def test_the_result_is_saved_and_a_summary_is_logged(
    ledger, shop, take, store, owner_url, audit_rows
):
    take(shop.lane, 100, 99, shop.a)
    report = ledger.run_daily_audit(store)
    with psycopg.connect(owner_url) as conn:
        rows = conn.execute(
            "SELECT godown_stock, shelf_expected, shelf_observed, gap, unresolved_units, "
            "unexplained, status FROM stock_audit WHERE run_id = %s",
            (report.run_id,),
        ).fetchall()
    assert rows == [(900, 100, 99, 1, 1, 0, "explained")]
    summary = audit_rows(action="ledger.audit.run", object_like=f"store:{store}")
    assert f"run={report.run_id}" in summary[0][2] and "findings=0" in summary[0][2]


def test_every_run_is_kept_separately(ledger, shop, store, owner_url):
    first, second = ledger.run_daily_audit(store), ledger.run_daily_audit(store)
    assert first.run_id != second.run_id
    with psycopg.connect(owner_url) as conn:
        count = conn.execute(
            "SELECT count(DISTINCT run_id) FROM stock_audit WHERE store_id = %s", (store,)
        ).fetchone()[0]
    assert count == 2


def test_the_audit_sends_old_pending_units_to_review(ledger, shop, take, clock, store, entry_state):
    event = take(shop.lane, 100, 99)  # nobody near
    clock.advance(minutes=300)
    report = ledger.run_daily_audit(store)
    assert len(report.escalations) == 1
    assert entry_state(event.entry_ids[0]) == "OpenCase"
    line = _line(report, shop.lays)
    assert (line.gap, line.unresolved, line.status) == (1, 1, "explained")  # still accounted for


def test_other_stores_are_left_out(ledger, shop, make_sku, make_lane, store):
    make_lane(make_sku("Elsewhere"), opening=1, store_id="another-store")
    report = ledger.run_daily_audit(store)
    assert [line.sku_id for line in report.lines] == [shop.lays.sku_id]


def test_a_store_with_nothing_gives_an_empty_report(ledger):
    report = ledger.run_daily_audit("store-with-no-lanes")
    assert report.lines == () and report.escalations == () and report.findings == ()


def test_the_whole_story_three_people_one_chocolate(
    ledger, make_user, login, make_sku, make_lane, make_track, clock, store
):
    """Stock arrives, three people stand at the rack, one chocolate goes, nobody pays."""
    manager = login(make_user("manager")).actor
    choc = make_sku("Dairy Milk")
    lane = make_lane(choc, opening=0)
    a, b, c = make_track(), make_track(), make_track()
    ledger.receive_stock(manager, store_id=store, sku_id=choc.sku_id, quantity=50)
    ledger.restock_lane(manager, lane, 5)
    clock.advance(seconds=1)
    ledger.ingest_shelf_event(
        lane, ts=clock.now, count_before=0, count_after=5, confidence=1, source="simulator"
    )
    clock.advance(seconds=30)
    ledger.ingest_shelf_event(
        lane,
        ts=clock.now,
        count_before=5,
        count_after=4,
        confidence=0.9,
        source="simulator",
        candidates=[Candidate(a, 0.6), Candidate(b, 0.3), Candidate(c, 0.1)],
    )
    # shopping goes on: nothing is charged and nothing is flagged
    assert ledger.run_daily_audit(store).lines[0].status == "explained"
    # B and C leave; they are less likely takers, so nobody is stopped
    assert ledger.record_line_crossing(b, "exit", "outbound", clock.now).escalation is None
    assert ledger.record_line_crossing(c, "exit", "outbound", clock.now).escalation is None
    # A, the most likely, leaves without paying: staff get a review case
    case = ledger.record_line_crossing(a, "exit", "outbound", clock.now).escalation
    assert case is not None and case.items == (("Dairy Milk", 1),)
    final = ledger.run_daily_audit(store).lines[0]
    assert (final.godown, final.shelf_expected, final.shelf_observed) == (45, 5, 4)
    assert (final.gap, final.unresolved, final.status) == (1, 1, "explained")
