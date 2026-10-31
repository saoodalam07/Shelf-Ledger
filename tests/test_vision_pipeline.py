"""The pipeline on scripted scenes: who did what, and what is (not) reported."""

from datetime import UTC, datetime

import numpy as np
import pytest

from shelfledger.vision import events as ev
from shelfledger.vision.calibrate import Calibrator
from shelfledger.vision.pipeline import Pipeline, crop_sharpness
from tests.vision_scene import (
    FPS,
    LANE_1,
    LANE_2,
    OPEN_AIR,
    SKU_A,
    SKU_B,
    SKU_C,
    SLOTS_1,
    SLOTS_2,
    T0,
    TROLLEY,
    Stage,
    config,
    holder_box,
    item,
    person,
    route,
    stock,
    with_carrier,
)

LANE2_FREE = (0.40, 0.82)  # a free spot on lane 2, below its own packets


def shelves(n1=3, n2=3):
    """Both racks with their own packets: n1 of Lays on lane 1, n2 of the other on lane 2."""
    return stock(SLOTS_1, SKU_A, n1) + stock(SLOTS_2, SKU_B, n2)


def lane1(n=3):
    return shelves(n, 3)


def of(stage, type_):
    return stage.of(type_)


def pick_to(stage, dest, *, start=1.0, end=3.0, sku=SKU_A, slot=2, rest=2.0, **kw):
    """Take the item on SLOTS_1[slot] from the rack to `dest`, carried all the way, then let go."""
    # the packet sits on its rack for a while first, so the camera has looked at it properly
    stage.run(3.0, lambda t: shelves(slot, 3) + [item(*SLOTS_1[slot], sku, **kw)])
    leg = route((start, end, SLOTS_1[slot], dest))

    def scene(t):
        return with_carrier(t, leg(t), start, end + 0.4, sku, **kw) + lane1(slot)

    stage.run(end + rest, scene)


def settle(stage, seconds=3.0, scene=lambda t: shelves()):
    stage.run(seconds, scene)


# ===================================================================== rack counts


def test_the_first_steady_picture_is_the_starting_point_not_an_event():
    st = Stage()
    settle(st)
    assert st.events == [] and st.pipeline.lanes[0].stable == 3 and st.pipeline.lanes[1].stable == 3


def test_a_person_takes_one_and_the_count_drop_names_them():
    st = Stage()
    settle(st)
    st.run(2, lambda t: [person(0.12, 0.5)] + lane1(2))  # a hand in front
    st.run(2, lambda t: lane1(2))
    [ev] = of(st, "shelf_count")
    assert ev["lane_id"] == str(LANE_1) and (ev["count_before"], ev["count_after"]) == (3, 2)
    assert 0.05 <= ev["confidence"] <= 0.99
    [cand] = ev["candidates"]
    assert cand["track_id"] == str(st.ids.issued[0]) and 0 < cand["score"] <= 1
    # the event time is when the new count began to hold, not when it was sent
    assert ev["ts"] > T0.replace(microsecond=0).isoformat()


def test_reaching_in_and_taking_nothing_reports_nothing():
    st = Stage()
    settle(st)
    st.run(3, lambda t: [person(0.12, 0.5)] + lane1(3))
    st.run(3, lambda t: lane1(3))
    assert st.events == [] and st.ids.issued == []


def test_a_short_dropout_is_not_a_missing_item():
    st = Stage()
    settle(st)
    st.run(0.5, lambda t: lane1(2))  # one packet not detected for half a second
    st.run(3, lambda t: lane1(3))
    assert of(st, "shelf_count") == []


def test_a_person_standing_in_front_freezes_the_count():
    st = Stage()
    settle(st)
    # for 8 seconds somebody stands there and the detector loses two packets behind them
    st.run(8, lambda t: [person(0.12, 0.5)] + lane1(1))
    st.run(0.5, lambda t: lane1(3))  # they leave; all three are still there
    st.run(3, lambda t: lane1(3))
    assert of(st, "shelf_count") == []


def test_a_packet_that_really_vanishes_without_a_person_is_still_reported():
    st = Stage()
    settle(st)
    st.run(4, lambda t: lane1(2))
    [ev] = of(st, "shelf_count")
    assert (ev["count_before"], ev["count_after"]) == (3, 2) and ev["candidates"] == []
    assert ev["confidence"] < 0.7  # nobody was seen taking it: the camera is less sure


def test_a_rise_is_reported_with_the_same_kind_of_event():
    st = Stage()
    st.run(3, lambda t: lane1(2))
    st.run(3, lambda t: lane1(3))
    [ev] = of(st, "shelf_count")
    assert (ev["count_before"], ev["count_after"]) == (2, 3)
    assert ev["confidence"] == pytest.approx(0.81)  # a packet appearing is trusted less (0.9 x 0.9)


def test_two_people_at_the_rack_are_both_named_and_the_closer_one_ranks_first():
    st = Stage()
    settle(st)
    near, far = person(0.10, 0.5), person(0.22, 0.0, h=0.5)
    st.run(2, lambda t: [near, far] + lane1(2))
    st.run(2, lambda t: lane1(2))
    [ev] = of(st, "shelf_count")
    assert len(ev["candidates"]) == 2
    scores = [c["score"] for c in ev["candidates"]]
    assert scores == sorted(scores, reverse=True) and scores[0] > scores[1]
    assert len({c["track_id"] for c in ev["candidates"]}) == 2


def test_at_most_25_people_are_named():
    st = Stage()
    settle(st)
    crowd = [person(0.02 + 0.03 * (i % 8), 0.45 + 0.1 * (i // 8), w=0.06, h=0.2) for i in range(32)]
    st.run(2, lambda t: crowd + lane1(2))
    st.run(2, lambda t: lane1(2))
    [ev] = of(st, "shelf_count")
    assert len(ev["candidates"]) == 25


def test_when_the_server_cannot_give_ids_the_count_still_goes_out_without_names():
    st = Stage()
    st.ids.fail = True
    settle(st)
    st.run(2, lambda t: [person(0.12, 0.5)] + lane1(2))
    st.run(2, lambda t: lane1(2))
    [ev] = of(st, "shelf_count")
    assert ev["candidates"] == [] and st.pipeline.stats["no_track_id"] >= 1
    assert st.ids.issued == []


def test_ids_that_blow_up_do_not_stop_the_camera():
    class Exploding:
        def open_track(self):
            raise RuntimeError("server on fire")

    st = Stage(ids=Exploding())
    settle(st)
    st.run(2, lambda t: [person(0.12, 0.5)] + lane1(2))
    st.run(2, lambda t: lane1(2))
    assert len(of(st, "shelf_count")) == 1


def test_people_who_do_nothing_never_get_an_id():
    st = Stage()
    settle(st)
    st.run(5, lambda t: [person(0.05 + 0.15 * t, 0.2, h=0.2), person(0.9 - 0.1 * t, 0.2, h=0.2)])
    assert st.ids.issued == []


# ======================================================================== the trolley


def test_picking_an_item_into_the_trolley_adds_a_line_and_ties_the_person_to_it():
    st = Stage()
    pick_to(st, TROLLEY)
    [link] = of(st, "cart_link_track")
    [add] = of(st, "cart_add")
    assert link["trolley_no"] == 7 and link["track_id"] == str(st.ids.issued[0])
    assert add["trolley_no"] == 7 and add["quantity"] == 1
    assert add["sku_id"] == str(SKU_A) and add["guess_sku_id"] == str(SKU_A)
    assert add["confidence"] >= 0.85
    kinds = [e.type for e in st.events]
    assert kinds.index("cart_link_track") < kinds.index("cart_add")  # tie first, then add
    assert len(of(st, "shelf_count")) == 1  # and the rack noticed the missing packet


def test_without_a_calibrator_nothing_reaches_the_bill_by_itself():
    st = Stage(calibrator=None)
    pick_to(st, TROLLEY)
    [add] = of(st, "cart_add")
    assert add["sku_id"] == str(SKU_A)  # named, so the cashier gets a line to confirm
    assert 0.3 <= add["confidence"] <= 0.80 < 0.85


def test_an_item_the_camera_cannot_name_goes_in_as_unknown_with_the_rack_as_a_hint():
    st = Stage()
    pick_to(st, TROLLEY, sim=0.30)  # looks like nothing it knows
    [add] = of(st, "cart_add")
    assert "sku_id" not in add and add["confidence"] == 0.0
    assert add["guess_sku_id"] == str(SKU_A)  # taken from lane 1: a hint for the cashier


def test_when_the_picture_and_the_rack_disagree_the_camera_is_less_sure():
    agree, clash = Stage(), Stage()
    for st, sku in ((agree, SKU_A), (clash, SKU_C)):
        pick_to(st, TROLLEY, sku=sku)
    a, c = of(agree, "cart_add")[0], of(clash, "cart_add")[0]
    assert c["confidence"] == pytest.approx(a["confidence"] * 0.6, abs=0.02)
    assert c["guess_sku_id"] == str(SKU_C)  # the picture's own best guess is kept
    assert clash.pipeline.stats["add_conflict"] == 1


def test_a_clash_that_leaves_very_little_confidence_drops_the_name():
    st = Stage(calibrator=Calibrator([0.0, 1.0], [0.0, 0.5]))
    pick_to(st, TROLLEY, sku=SKU_C)
    [add] = of(st, "cart_add")
    assert "sku_id" not in add and add["confidence"] < 0.3


def test_an_item_hidden_for_a_moment_inside_the_basket_is_not_added_twice():
    st = Stage()
    settle(st)
    leg = route((1.0, 3.0, SLOTS_1[2], TROLLEY))

    def scene(t):
        d = with_carrier(t, leg(t), 1.0, 3.4, SKU_A) + lane1(2)
        return [x for x in d if not (x.role == "item" and 4.0 <= t < 5.2 and x.box.center[0] > 0.6)]

    st.run(8, scene)
    assert len(of(st, "cart_add")) == 1
    assert st.pipeline.stats["trolley_refound"] >= 1


def test_what_is_already_in_the_basket_at_start_up_is_not_added():
    st = Stage()
    st.run(4, lambda t: [item(*TROLLEY, SKU_A), item(0.75, 0.8, SKU_B)])
    assert of(st, "cart_add") == [] and st.pipeline.stats["trolley_baseline"] == 2


def test_an_item_that_appears_in_the_basket_with_nobody_near_is_never_billed():
    st = Stage()
    st.run(3, lambda t: [])
    st.run(3, lambda t: [item(*TROLLEY, SKU_A)])
    [line] = of(st, "cart_add")
    # a line for the cashier to check: no product, no confidence, only a hint
    assert "sku_id" not in line and line["confidence"] == 0.0
    assert line["guess_sku_id"] == str(SKU_A)
    assert st.pipeline.stats["trolley_unexplained"] == 1
    assert st.pipeline.stats["cart_review_adds"] == 1


def test_a_hand_that_was_there_a_moment_ago_still_explains_the_arrival():
    st = Stage()
    st.run(3, lambda t: [])
    hand_at_basket = person(TROLLEY[0] - 0.06, TROLLEY[1] - 0.2, w=0.12, h=0.4)
    st.run(1.0, lambda t: [hand_at_basket])  # the hand is seen next to the basket...
    # ...is hidden (blur) as the packet lands, and the packet is steady a moment later
    st.run(3, lambda t: [item(*TROLLEY, SKU_A)])
    [line] = of(st, "cart_add")
    # a hand was near, but the packet was never seen coming in from outside: a line to check
    assert "sku_id" not in line and line["guess_sku_id"] == str(SKU_A)
    assert st.pipeline.stats["trolley_unexplained"] == 0
    assert st.pipeline.stats["trolley_born_inside"] == 1


def test_a_hand_seen_long_ago_does_not_explain_it():
    st = Stage()
    st.run(1.0, lambda t: [person(TROLLEY[0] - 0.06, TROLLEY[1] - 0.2, w=0.12, h=0.4)])
    st.run(5.0, lambda t: [])
    st.run(3, lambda t: [item(*TROLLEY, SKU_A)])
    [line] = of(st, "cart_add")
    assert "sku_id" not in line


def test_a_box_inside_a_packet_long_settled_in_the_basket_is_never_billed():
    st = Stage()
    st.run(3, lambda t: [item(*TROLLEY, SKU_A)])  # already there at start-up: the baseline
    hand = person(TROLLEY[0] - 0.06, TROLLEY[1] - 0.2, w=0.12, h=0.4)
    # a half-hidden packet shows up *inside* the settled one while a hand is near
    st.run(3, lambda t: [hand, item(*TROLLEY, SKU_A), item(*TROLLEY, SKU_B, w=0.02, h=0.03)])
    adds = of(st, "cart_add")
    assert all("sku_id" not in a for a in adds)  # nothing reaches the bill by itself
    assert st.pipeline.stats["trolley_stacked"] == 1


def _remove(sku, t):
    return ev.cart_remove(1, sku, 1, datetime.fromtimestamp(t, UTC))


def _add(sku, t, conf=0.9):
    return ev.cart_add(1, sku, 1, conf, sku, datetime.fromtimestamp(t, UTC))


def test_a_removal_followed_at_once_by_the_same_product_going_in_is_a_flicker():
    p = Stage().pipeline
    assert p._through_ledger(10.0, [_remove(SKU_A, 10.0)]) == []  # held back for a moment
    assert p._through_ledger(10.5, [_add(SKU_A, 10.5, 0.57)]) == []  # same product back: both gone
    assert p._through_ledger(14.0, []) == []
    assert p.stats["flicker_cancelled"] == 1


def test_a_removal_nothing_contradicts_is_sent_after_the_hold_and_booked():
    p = Stage().pipeline
    p._through_ledger(5.0, [_add(SKU_A, 5.0)])
    assert p.ledger[(1, str(SKU_A))] == 1
    assert p._through_ledger(10.0, [_remove(SKU_A, 10.0)]) == []
    [sent] = p._through_ledger(12.5, [])
    assert sent.type == "cart_remove" and p.ledger[(1, str(SKU_A))] == 0


def test_a_removal_of_one_product_is_not_cancelled_by_another_going_in():
    p = Stage().pipeline
    p._through_ledger(10.0, [_remove(SKU_A, 10.0)])
    [added] = p._through_ledger(10.5, [_add(SKU_B, 10.5)])
    assert added.type == "cart_add"
    [sent] = p._through_ledger(13.0, [])
    assert sent.type == "cart_remove"


def test_the_removals_still_waiting_go_out_when_the_video_ends():
    p = Stage().pipeline
    p._through_ledger(10.0, [_remove(SKU_A, 10.0)])
    assert [e.type for e in p.flush()] == ["cart_remove"] and p.flush() == []


def test_a_new_box_over_a_packet_already_billed_with_the_same_name_is_not_billed_twice():
    st = Stage()
    pick_to(st, TROLLEY, rest=0.5)
    assert [a["sku_id"] for a in of(st, "cart_add")] == [str(SKU_A)]
    st.run(1.0, lambda t: [item(*TROLLEY, SKU_A)])  # it sits in the basket, seen every picture
    # a second packet with the same name is carried in and lands right on top of it
    leg = route((1.0, 3.0, SLOTS_1[1], TROLLEY))

    def scene(t):
        return with_carrier(t, leg(t), 1.0, 3.4, SKU_A) + [item(*TROLLEY, SKU_A)]

    st.run(5.0, scene)
    billed = [a for a in of(st, "cart_add") if "sku_id" in a]
    assert len(billed) == 1
    assert st.pipeline.stats["add_duplicate_overlap"] == 1


def test_a_billed_packet_whose_box_slips_out_and_back_is_not_billed_again():
    st = Stage()
    pick_to(st, TROLLEY)
    assert len(of(st, "cart_add")) == 1
    pipe = st.pipeline
    [tr] = [x for x in pipe._items.confirmed() if x.extra["it"].in_cart == 0]
    out: list = []
    pipe._enter_trolley(99.0, tr, tr.extra["it"], pipe.trolleys[0], out)  # it "comes in" again
    assert out == [] and pipe.stats["reentry_not_added"] == 1


def test_two_items_into_the_basket_make_two_separate_lines():
    st = Stage()
    settle(st)
    leg1 = route((1.0, 3.0, SLOTS_1[2], TROLLEY))
    leg2 = route((4.5, 6.5, SLOTS_2[2], (0.72, 0.85)))
    hand = route(  # one shopper, hand to basket, hand to the second rack, hand to basket again
        (1.0, 3.0, SLOTS_1[2], TROLLEY),
        (3.4, 4.5, TROLLEY, SLOTS_2[2]),
        (4.5, 6.5, SLOTS_2[2], (0.72, 0.85)),
    )

    def scene(t):
        d = shelves(2, 2) + [holder_box(*hand(t))] * (1.0 <= t < 7.0)
        return d + [item(*leg1(t), SKU_A), item(*leg2(t), SKU_B)]

    st.run(9, scene)
    adds = of(st, "cart_add")
    assert [a["sku_id"] for a in adds] == [str(SKU_A), str(SKU_B)]
    assert len(of(st, "cart_link_track")) == 1  # the same person, tied once


def test_an_item_carried_back_out_of_the_basket_is_removed_from_the_bill():
    st = Stage()
    settle(st)
    leg_in = route((1.0, 3.0, SLOTS_1[2], TROLLEY))
    leg_out = route((6.0, 8.0, TROLLEY, OPEN_AIR))

    def scene(t):
        x, y = leg_in(t) if t < 5 else leg_out(t)
        carried = 1.0 <= t < 3.4 or 5.8 <= t < 9
        return with_carrier(t, (x, y), 0, 0, SKU_A) + [holder_box(x, y)] * carried + lane1(2)

    st.run(10, scene)
    [rm] = of(st, "cart_remove")
    assert rm["trolley_no"] == 7 and rm["sku_id"] == str(SKU_A) and rm["quantity"] == 1
    assert len(of(st, "cart_add")) == 1


def test_a_packet_still_mostly_inside_the_basket_does_not_count_as_taken_out():
    from types import SimpleNamespace

    from shelfledger.vision.types import Box

    st = Stage()
    st.run(1, lambda t: [])
    trolley = st.pipeline.trolleys[0]
    inside = SimpleNamespace(box=Box(0.70, 0.60, 0.80, 0.80))
    half_out = SimpleNamespace(box=Box(0.55, 0.60, 0.67, 0.80))
    outside = SimpleNamespace(box=Box(0.20, 0.60, 0.30, 0.80))
    assert st.pipeline._mostly_inside(inside, trolley)
    assert not st.pipeline._mostly_inside(half_out, trolley)
    assert not st.pipeline._mostly_inside(outside, trolley)


def test_a_removal_the_camera_is_only_half_sure_of_is_not_reported():
    st = Stage()
    settle(st, scene=lambda t: shelves(2, 3))  # the packet is first seen when it is picked up
    leg_in = route((1.0, 3.0, SLOTS_1[2], TROLLEY))
    leg_out = route((6.0, 8.0, TROLLEY, OPEN_AIR))

    def scene(t):
        x, y = leg_in(t) if t < 5 else leg_out(t)
        carried = 1.0 <= t < 3.4 or 5.8 <= t < 9
        sku = (
            SKU_A if t < 2.0 else None
        )  # in the hand and in the basket it looks like nothing known
        return [item(x, y, sku)] + [holder_box(x, y)] * carried + lane1(2)

    st.run(10, scene)
    # half the frames said Lays, half said nothing: a name, but not one to take off a bill with
    assert len(of(st, "cart_add")) == 1
    assert of(st, "cart_remove") == [] and st.pipeline.stats["remove_unclear"] == 1


def test_a_removal_the_camera_is_sure_of_is_reported_even_when_a_few_frames_are_unclear():
    st = Stage()
    settle(st)
    leg_in = route((1.0, 3.0, SLOTS_1[2], TROLLEY))
    leg_out = route((6.0, 8.0, TROLLEY, OPEN_AIR))

    def scene(t):
        x, y = leg_in(t) if t < 5 else leg_out(t)
        carried = 1.0 <= t < 3.4 or 5.8 <= t < 9
        sku = SKU_A if (t < 6.5 or t > 7.0) else None
        return [item(x, y, sku)] + [holder_box(x, y)] * carried + lane1(2)

    st.run(10, scene)
    assert len(of(st, "cart_remove")) == 1


def test_a_removal_is_named_from_the_pictures_taken_outside_not_from_inside():
    # the box lived among the other packets as product A; what comes out in the hand is product B
    st = Stage()
    settle(st)
    leg_in = route((1.0, 3.0, SLOTS_1[2], TROLLEY))
    leg_out = route((6.0, 8.0, TROLLEY, OPEN_AIR))

    def scene(t):
        x, y = leg_in(t) if t < 5 else leg_out(t)
        carried = 1.0 <= t < 3.4 or 5.8 <= t < 9
        sku = SKU_A if t < 6.2 else SKU_B
        return [item(x, y, sku)] + [holder_box(x, y)] * carried + lane1(2)

    st.run(10, scene)
    [rm] = of(st, "cart_remove")
    assert rm["sku_id"] == str(SKU_B)


def test_an_item_hardly_seen_outside_is_removed_under_the_name_it_had_inside():
    st = Stage()
    settle(st)
    leg_in = route((1.0, 3.0, SLOTS_1[2], TROLLEY))
    leg_out = route((6.0, 8.0, TROLLEY, OPEN_AIR))
    left = []  # filled when the camera side has noticed the item left the basket
    st.pipeline.trace = lambda kind, info: (
        left.append(info) if kind == "zone" and info["from"] == ["trolley", 0] else None
    )

    def scene(t):
        x, y = leg_in(t) if t < 5 else leg_out(t)
        carried = 1.0 <= t < 3.4 or 5.8 <= t < 9
        # out of the picture the moment the camera side has noticed it left the basket
        return ([] if left else [item(x, y, SKU_A)]) + [holder_box(x, y)] * carried + lane1(2)

    st.run(12, scene)
    [rm] = of(st, "cart_remove")
    assert rm["sku_id"] == str(SKU_A)


def test_an_item_that_goes_back_into_the_basket_before_it_is_settled_was_never_removed():
    st = Stage()
    settle(st)
    leg_in = route((1.0, 3.0, SLOTS_1[2], TROLLEY))
    out_and_back = route((6.0, 6.5, TROLLEY, OPEN_AIR), (6.5, 7.0, OPEN_AIR, TROLLEY))

    def scene(t):
        x, y = leg_in(t) if t < 5 else out_and_back(t)
        carried = 1.0 <= t < 3.4 or 5.8 <= t < 7.4
        return [item(x, y, SKU_A)] + [holder_box(x, y)] * carried + lane1(2)

    st.run(10, scene)
    assert of(st, "cart_remove") == [] and len(of(st, "cart_add")) == 1


def test_standing_at_the_handle_ties_the_person_to_the_trolley_once():
    st = Stage()
    handle_person = person(0.7, 0.0, w=0.12, h=0.42)  # feet at y=0.42, inside the handle zone
    st.run(0.8, lambda t: [handle_person])
    assert of(st, "cart_link_track") == []  # not long enough yet
    st.run(1.5, lambda t: [handle_person])
    [link] = of(st, "cart_link_track")
    assert link["trolley_no"] == 7 and link["track_id"] == str(st.ids.issued[0])
    st.run(3, lambda t: [handle_person])
    st.run(1, lambda t: [])
    st.run(3, lambda t: [handle_person])
    assert len(of(st, "cart_link_track")) == 1  # never twice for the same pair


def test_walking_past_the_handle_does_not_tie_anyone():
    st = Stage()
    st.run(4, lambda t: [person(0.1 + 0.2 * t, 0.0, h=0.42)])
    assert of(st, "cart_link_track") == [] and st.ids.issued == []


def test_with_no_recognizer_racks_are_still_counted_and_lines_are_unknown_hints():
    cfg = config()
    st = Stage(cfg=cfg)
    st.pipeline = Pipeline(cfg, ids=st.ids, recognize=None)
    pick_to(st, TROLLEY)
    [add] = of(st, "cart_add")
    assert "sku_id" not in add and add["confidence"] == 0.0 and add["guess_sku_id"] == str(SKU_A)
    assert len(of(st, "shelf_count")) == 1


# ========================================================== put-backs and wrong racks


def carry_out_and_back(stage, back_to, *, sku=SKU_A, **kw):
    """Take SLOTS_1[2] into the open, then bring it to `back_to`."""
    out = route((1.0, 2.0, SLOTS_1[2], OPEN_AIR), (3.0, 4.0, OPEN_AIR, back_to))

    def scene(t):
        pos = out(t)
        return with_carrier(t, pos, 1.0, 4.6, sku, **kw) + lane1(2)

    stage.run(8, scene)


def test_putting_a_packet_back_on_its_own_rack_is_reported_for_that_person():
    st = Stage()
    settle(st)
    carry_out_and_back(st, SLOTS_1[2])
    [pb] = of(st, "put_back")
    assert pb["lane_id"] == str(LANE_1) and pb["quantity"] == 1
    assert pb["track_id"] == str(st.ids.issued[0])
    counts = of(st, "shelf_count")
    assert [(c["count_before"], c["count_after"]) for c in counts] == [(3, 2), (2, 3)]


def test_a_put_back_needs_the_camera_to_be_sure_of_the_product():
    st = Stage()
    settle(st)
    carry_out_and_back(st, SLOTS_1[2], sim=0.45)  # in the hand it looks like nothing it knows
    assert of(st, "put_back") == [] and st.pipeline.stats["put_back_unsure"] == 1


def test_a_put_back_needs_to_know_who_did_it():
    st = Stage()
    settle(st)
    out = route((1.0, 2.0, SLOTS_1[2], OPEN_AIR), (3.0, 4.0, OPEN_AIR, SLOTS_1[2]))
    st.run(8, lambda t: [item(*out(t), SKU_A)] + lane1(2))
    assert of(st, "put_back") == []


def test_a_packet_left_on_the_wrong_rack_is_a_sighting_not_a_put_back():
    st = Stage()
    settle(st)
    carry_out_and_back(st, LANE2_FREE)
    assert of(st, "put_back") == []
    [s] = of(st, "shelf_sighting")
    assert s["found_lane_id"] == str(LANE_2) and s["sku_id"] == str(SKU_A) and s["quantity"] == 1
    assert s["track_id"] == str(st.ids.issued[0])


def test_the_wrong_packet_is_not_counted_as_stock_of_the_rack_it_sits_on():
    st = Stage()
    settle(st)
    carry_out_and_back(st, LANE2_FREE)
    lane2_counts = [c for c in of(st, "shelf_count") if c["lane_id"] == str(LANE_2)]
    assert lane2_counts == []  # lane 2 still has its 2 own packets; Lays does not make it 3


def test_taking_the_wrong_packet_away_closes_the_sighting():
    st = Stage()
    settle(st)
    carry_out_and_back(st, LANE2_FREE)
    out2 = route((0.5, 1.5, LANE2_FREE, OPEN_AIR))

    def scene(t):
        return with_carrier(t, out2(t), 0.0, 2.2, SKU_A) + lane1(2)

    st.run(5, scene)
    [gone] = of(st, "shelf_gone")
    assert gone["found_lane_id"] == str(LANE_2) and gone["sku_id"] == str(SKU_A)


def test_a_product_that_belongs_nowhere_here_is_also_a_sighting():
    st = Stage()
    settle(st)
    walk_in = route((0.5, 2.5, OPEN_AIR, LANE2_FREE))  # a packet brought from elsewhere

    def scene(t):
        return shelves() + with_carrier(t, walk_in(t), 0.0, 3.0, SKU_C)

    st.run(7, scene)
    [s] = of(st, "shelf_sighting")
    assert s["sku_id"] == str(SKU_C) and s["found_lane_id"] == str(LANE_2)
    assert s["track_id"] == str(st.ids.issued[0])


def test_a_doubtful_wrong_product_is_not_called_wrong():
    st = Stage()
    settle(st)
    carry_out_and_back(st, LANE2_FREE, sim=0.55)  # probably Lays, but not sure enough to say so
    assert of(st, "shelf_sighting") == []


def test_two_wrong_packets_on_one_rack_report_the_total_there():
    st = Stage()
    settle(st)
    both = [item(0.40, 0.82, SKU_A), item(0.48, 0.82, SKU_A)]
    st.run(4, lambda t: lane1(3) + both[:1])
    st.run(4, lambda t: lane1(3) + both)
    quantities = [s["quantity"] for s in of(st, "shelf_sighting")]
    assert quantities == [1, 2]


# ======================================================================= lines & people


def walker(y_from, y_to, secs, x=0.4):
    def scene(t):
        f = min(1.0, t / secs)
        return [person(x, y_from + (y_to - y_from) * f - 0.4, h=0.4)]  # feet at y

    return scene


def shopper(feet):
    """One shopper whose feet are at height feet(t) on the picture, standing at x = 0.12."""
    return lambda t: person(0.12, feet(t) - 0.40)


def takes_one_then(st, feet, seconds):
    """At the rack for two seconds (one packet disappears: this person gets an ID), then
    follows the path `feet`."""

    def scene(t):
        n = 3 if t < 1.5 else 2
        return [shopper(feet)(t)] + shelves(n, 3)

    st.run(seconds, scene)


def test_a_person_with_an_id_walking_out_and_back_is_reported_both_ways():
    st = Stage()
    settle(st)
    path = route((2.0, 5.0, (0, 0.9), (0, 0.02)), (6.0, 9.0, (0, 0.02), (0, 0.9)))
    takes_one_then(st, lambda t: path(t)[1], 10.0)
    crossings = of(st, "line_crossing")
    assert [(c["line"], c["direction"]) for c in crossings] == [
        ("exit", "outbound"),
        ("exit", "inbound"),
    ]
    assert {c["track_id"] for c in crossings} == {str(st.ids.issued[0])}
    assert crossings[0]["ts"] < crossings[1]["ts"]


def test_a_person_without_an_id_crossing_is_not_reported():
    st = Stage()
    st.run(4, walker(0.8, 0.0, 3.0))
    assert of(st, "line_crossing") == [] and st.ids.issued == []


def test_standing_on_the_line_does_not_flicker_crossings():
    st = Stage()
    settle(st)
    jitter = np.random.default_rng(1)
    path = route((2.0, 4.0, (0, 0.9), (0, 0.16)))
    takes_one_then(st, lambda t: path(t)[1] + (0.002 * jitter.normal() if t > 4 else 0), 9.0)
    assert of(st, "line_crossing") == []  # wobbling inside the dead band is not walking out
    assert st.ids.issued  # (and this person did have an ID, so silence is the dead band's doing)


def test_billing_line_uses_its_own_name():
    cfg = config()
    data = cfg.model_dump(mode="json")
    data["lines"] = [{"kind": "billing", "p": [0, 0.15], "q": [1, 0.15], "inbound_side": "left"}]
    import json

    from shelfledger.vision.config import parse_config

    st = Stage(cfg=parse_config(json.dumps(data)))
    settle(st)
    path = route((2.0, 5.0, (0, 0.9), (0, 0.02)))
    takes_one_then(st, lambda t: path(t)[1], 7.0)
    [c] = of(st, "line_crossing")
    assert c["line"] == "billing" and c["direction"] == "inbound"  # "left" = the upper side


# ===================================================================== losing and finding a person

LOOK_A = np.eye(8, dtype=np.float32)[0]
LOOK_B = np.eye(8, dtype=np.float32)[1]


def vanishes_then(st, newcomers, *, gap=3.0, a_takes=True, seconds=3.0):
    """Person A (look A) is at the rack for 2 s, takes one packet (so gets an ID unless
    `a_takes` is False), and leaves the picture. `gap` s later the newcomers (x, look) appear."""
    settle(st)

    def scene(t):
        n = 3 if (t < 1.5 or not a_takes) else 2
        a = [person(0.12, look=LOOK_A)] if t < 2.0 else []
        b = [person(x, look=look) for x, look in newcomers] if t >= 2.0 + 2.0 + gap else []
        return a + b + shelves(n, 3)

    st.run(2.0 + 2.0 + gap + seconds, scene)


def test_a_person_who_comes_back_looking_the_same_is_the_same_visit():
    st = Stage()
    vanishes_then(st, [(0.20, LOOK_A)], gap=1.0)
    [h] = of(st, "track_handoff")
    assert len(st.ids.issued) == 2
    assert (h["old_track_id"], h["new_track_id"]) == tuple(str(i) for i in st.ids.issued)
    assert st.pipeline.stats["handoffs"] == 1
    # coming back is not a crossing: nobody walked over a line
    assert of(st, "line_crossing") == []


def test_a_newcomer_who_looks_different_is_not_linked():
    st = Stage()
    vanishes_then(st, [(0.20, LOOK_B)], gap=1.0)
    assert of(st, "track_handoff") == [] and st.pipeline.stats["handoffs"] == 0


def test_a_newcomer_far_from_where_the_person_vanished_is_not_linked():
    st = Stage()
    vanishes_then(st, [(0.80, LOOK_A)], gap=1.0)
    assert of(st, "track_handoff") == []


def test_two_newcomers_who_both_fit_are_not_guessed_between():
    st = Stage()
    vanishes_then(st, [(0.20, LOOK_A), (0.30, LOOK_A)], gap=1.0)
    assert of(st, "track_handoff") == []
    assert st.pipeline.stats["handoff_ambiguous"] >= 1


def test_someone_who_never_had_an_id_is_not_linked_to_anyone():
    st = Stage()
    vanishes_then(st, [(0.20, LOOK_A)], gap=1.0, a_takes=False)
    assert of(st, "track_handoff") == [] and st.ids.issued == []


def test_a_return_after_the_window_is_a_new_visit():
    st = Stage()
    vanishes_then(st, [(0.20, LOOK_A)], gap=9.0)
    assert of(st, "track_handoff") == []


# ===================================================================== robustness


def test_every_event_the_camera_makes_is_one_the_server_accepts():
    from shelfledger.api.routes.devices import _EVENT

    st = Stage()
    pick_to(st, TROLLEY)  # a cart add, a count drop, a link
    carry_out_and_back(st, SLOTS_1[0])  # a put back
    kinds = {e.type for e in st.events}
    assert {"shelf_count", "cart_add"} <= kinds
    for e in st.events:
        _EVENT.validate_json(__import__("json").dumps(e.payload, default=str))


def test_frame_time_must_have_a_time_zone():
    st = Stage()
    with pytest.raises(ValueError):
        st.pipeline.process(T0.replace(tzinfo=None), [])


def test_weak_detections_are_ignored():
    st = Stage()
    weak_person = person(0.12, score=0.2)
    weak_item = item(*SLOTS_1[0], SKU_A, score=0.1)
    st.run(3.0, lambda t: [weak_person, weak_item])
    assert st.events == [] and st.ids.issued == []


def test_a_flood_of_detections_is_survived():
    st = Stage()
    rng = np.random.default_rng(3)
    boxes = rng.uniform(0.0, 0.9, size=(1000, 2))
    flood = [item(float(x), float(y), SKU_A) for x, y in boxes]
    st.run(1.0, lambda t: flood)  # must neither crash nor take forever
    assert st.pipeline.stats["frames"] == int(FPS)


def test_a_clock_that_steps_back_does_not_break_the_camera():
    st = Stage()
    settle(st)
    st.frame -= int(FPS * 2)  # time jumps backwards two seconds
    settle(st)
    assert st.events == []  # nothing happened, nothing is invented
    st.run(2.0, lambda t: shelves(2, 3))
    assert [e["count_after"] for e in of(st, "shelf_count")] == [2]


def test_a_picture_with_nothing_in_it_is_a_blind_camera_not_a_robbery():
    st = Stage()
    settle(st)
    st.run(20.0, lambda t: [])  # lens covered, lights off, or the detector stopped finding anything
    settle(st)  # and the picture comes back, unchanged
    assert st.events == []
    assert st.pipeline.stats["blank_frames"] == 20 * FPS


def test_a_real_change_while_blind_is_still_reported_once_the_picture_returns():
    st = Stage()
    settle(st)
    st.run(5.0, lambda t: [])
    st.run(3.0, lambda t: shelves(2, 3))  # one packet really is gone
    assert [(c["count_before"], c["count_after"]) for c in of(st, "shelf_count")] == [(3, 2)]


def test_one_empty_frame_does_not_hide_a_removal_that_follows():
    st = Stage()
    settle(st)
    st.step()  # a single blank frame
    st.run(3.0, lambda t: shelves(2, 3))
    assert len(of(st, "shelf_count")) == 1


def test_two_lost_people_who_both_fit_one_newcomer_are_not_guessed_between():
    st = Stage()
    settle(st)

    def scene(t):
        n = 3 if t < 1.5 else 1
        both = [person(0.10, 0.5, look=LOOK_A), person(0.22, 0.0, h=0.5, look=LOOK_A)]
        newcomer = [person(0.17, 0.3, look=LOOK_A)] if t >= 5.0 else []
        return (both if t < 2.0 else []) + newcomer + shelves(n, 3)

    st.run(8.0, scene)
    assert len(st.ids.issued) >= 2  # both were named at the rack
    assert of(st, "track_handoff") == []
    assert st.pipeline.stats["handoff_ambiguous"] >= 1


def test_a_clothing_reading_that_fails_later_does_not_forget_the_good_one():
    st = Stage()
    settle(st)

    def scene(t):
        n = 3 if t < 1.5 else 2
        look = LOOK_A if t < 0.5 else None  # later frames: no readable look
        a = [person(0.12, look=look)] if t < 2.0 else []
        b = [person(0.20, look=LOOK_A)] if t >= 5.0 else []
        return a + b + shelves(n, 3)

    st.run(8.0, scene)
    assert len(of(st, "track_handoff")) == 1


def _no_ids(x):
    """Person-track ids are random per run; everything else must match."""
    if isinstance(x, dict):
        return {k: ("-" if k == "track_id" else _no_ids(v)) for k, v in x.items()}
    if isinstance(x, list):
        return [_no_ids(v) for v in x]
    return x


def test_the_trace_hook_shows_the_votes_behind_an_add_and_changes_nothing():
    plain = Stage()
    pick_to(plain, TROLLEY)
    traced = Stage()
    seen = []
    traced.pipeline.trace = lambda kind, info: seen.append((kind, dict(info)))
    pick_to(traced, TROLLEY)
    assert [_no_ids(e.payload) for e in traced.events] == [_no_ids(e.payload) for e in plain.events]
    kinds = {k for k, _ in seen}
    assert {"vote", "cart_add", "track", "zone"} <= kinds
    [add] = [i for k, i in seen if k == "cart_add"]
    assert add["frames_voted"] >= 1 and str(SKU_A) in add["votes"]
    assert add["confidence"] >= 0.85 and "track" in add and "t" in add


def test_the_trace_hook_reports_an_item_that_appeared_with_nobody_near():
    st = Stage()
    seen = []
    st.pipeline.trace = lambda kind, info: seen.append((kind, dict(info)))
    st.run(3, lambda t: [])
    st.run(3, lambda t: [item(*TROLLEY, SKU_A)])
    [row] = [i for k, i in seen if k == "unexplained"]
    assert row["frames_voted"] >= 1 and str(SKU_A) in row["votes"] and "t" in row


def test_an_item_first_seen_inside_the_basket_is_named_as_a_hint_but_not_billed():
    """It is born in the basket, so nobody saw it come in: the add waits for a few pictures to
    name it, and goes to the cashier as a line to check."""
    st = Stage()
    settle(st)
    st.run(3, lambda t: shelves() + [item(*TROLLEY, SKU_B), holder_box(*TROLLEY)])
    [add] = of(st, "cart_add")
    assert "sku_id" not in add and add["guess_sku_id"] == str(SKU_B)
    assert st.pipeline.stats["cart_review_adds"] == 1


def test_an_item_seen_in_the_basket_for_a_blink_is_still_added_when_it_vanishes():
    st = Stage()
    settle(st)
    st.run(0.5, lambda t: shelves() + [item(*TROLLEY, SKU_B), holder_box(*TROLLEY)])
    st.run(4, lambda t: shelves())  # gone before it settled; the track ends
    assert len(of(st, "cart_add")) == 1


# ===================================================================== a trolley that moves


def basket(x1, y1, x2, y2, score=0.9):
    from shelfledger.vision.types import Box, Detection

    return Detection(Box(x1, y1, x2, y2), "trolley", score)


def zone_at(stage, x, y):
    from shelfledger.vision.types import Box

    return stage.pipeline._zone_of(Box(x - 0.02, y - 0.02, x + 0.02, y + 0.02))


def test_a_basket_box_that_swallows_what_is_beside_it_is_ignored_for_a_while():
    st = Stage()
    st.run(2.0, lambda t: [basket(0.05, 0.25, 0.45, 0.95)])
    beside = (0.60, 0.50)  # a packet on the table next to the basket
    assert zone_at(st, *beside) is None
    st.run(1.0, lambda t: [basket(0.05, 0.25, 0.80, 0.95)])  # a box that took the packet in
    assert zone_at(st, *beside) is None
    assert st.pipeline.stats["trolley_box_rejected"] > 0


def test_a_basket_that_really_became_bigger_is_followed_after_a_while():
    st = Stage()
    st.run(2.0, lambda t: [basket(0.05, 0.25, 0.45, 0.95)])
    st.run(4.0, lambda t: [basket(0.05, 0.10, 0.80, 0.99)])  # the camera came closer
    assert zone_at(st, 0.60, 0.50) == ("trolley", 0)


def test_the_detected_trolley_carries_its_opening_along():
    st = Stage()
    spot = (0.80, 0.35)  # above the drawn opening (it starts at y = 0.55)
    assert zone_at(st, *spot) is None
    st.run(1.0, lambda t: [basket(0.65, 0.25, 0.95, 0.65)])  # the basket was moved up
    assert zone_at(st, *spot) == ("trolley", 0)


def test_a_hidden_trolley_keeps_its_last_place_for_a_while_then_the_drawn_one_returns():
    st = Stage()
    st.run(1.0, lambda t: [basket(0.65, 0.25, 0.95, 0.65)])
    st.run(1.0, lambda t: [])  # a hand covers it: still there
    assert zone_at(st, 0.80, 0.35) == ("trolley", 0)
    st.run(6.0, lambda t: [])  # not seen for good
    assert zone_at(st, 0.80, 0.35) is None
    assert zone_at(st, 0.80, 0.78) == ("trolley", 0)  # the drawn opening is used again


def test_a_weak_trolley_detection_is_ignored():
    st = Stage()
    st.run(1.0, lambda t: [basket(0.65, 0.25, 0.95, 0.65, score=0.3)])
    assert zone_at(st, 0.80, 0.35) is None


def test_a_trolley_box_far_from_any_configured_trolley_is_not_taken():
    st = Stage()
    st.run(1.0, lambda t: [basket(0.02, 0.02, 0.12, 0.12)])
    assert zone_at(st, 0.07, 0.07) is None


def test_the_trolley_opening_follows_smoothly_and_is_traced():
    st = Stage()
    rows = []
    st.pipeline.trace = lambda kind, info: rows.append((kind, info))
    st.run(1.0, lambda t: [basket(0.65, 0.25, 0.95, 0.65)])
    st.run(1.0, lambda t: [basket(0.65, 0.26, 0.95, 0.66)])
    baskets = [i for k, i in rows if k == "basket"]
    assert baskets and baskets[0]["trolley"] == 0 and len(baskets[0]["poly"]) == 4


# ===================================================================== a track that jumps


def the_guess(stage):
    [tr] = stage.pipeline._items.confirmed()
    return tr.extra["it"].voter.decide().guess_sku_id


def test_a_track_that_turns_into_another_packet_is_named_afresh():
    st = Stage()
    spot = SLOTS_2[0]
    st.run(4.0, lambda t: [item(*spot, SKU_A)])  # a long, well-named life as product A
    assert the_guess(st) == SKU_A
    st.run(2.0, lambda t: [item(*spot, SKU_B)])  # the same box now shows product B
    assert the_guess(st) == SKU_B
    assert st.pipeline.stats["identity_switches"] == 1


def test_one_odd_picture_does_not_rename_a_track():
    st = Stage()
    spot = SLOTS_2[0]
    st.run(4.0, lambda t: [item(*spot, SKU_A)])
    st.run(1 / FPS, lambda t: [item(*spot, SKU_B)])  # a single frame of something else
    st.run(2.0, lambda t: [item(*spot, SKU_A)])
    assert the_guess(st) == SKU_A and st.pipeline.stats["identity_switches"] == 0


def test_a_weak_disagreement_does_not_rename_a_track():
    st = Stage()
    spot = SLOTS_2[0]
    st.run(4.0, lambda t: [item(*spot, SKU_A)])
    st.run(3.0, lambda t: [item(*spot, SKU_B, sim=0.65)])  # B, but only just alike
    assert the_guess(st) == SKU_A and st.pipeline.stats["identity_switches"] == 0


# ===================================================================== blurred pictures


def _sharp_crop():
    rng = np.random.default_rng(1)
    return rng.integers(0, 255, (60, 80, 3), dtype=np.uint8)  # a lot of detail


def _blurred_crop():
    import cv2

    return cv2.GaussianBlur(_sharp_crop(), (0, 0), 6)


def test_sharpness_tells_a_sharp_picture_from_a_blurred_one_whatever_its_size():
    sharp, blurred = crop_sharpness(_sharp_crop()), crop_sharpness(_blurred_crop())
    assert sharp > 10 * max(blurred, 1.0)
    assert crop_sharpness(None) == 0.0
    big = np.kron(_sharp_crop(), np.ones((4, 4, 1), np.uint8))  # same picture, 4 times larger
    assert crop_sharpness(big) > 10 * max(blurred, 1.0)


def _stage_with_crops(limit, crop, patience=6):
    st = Stage(cfg=config(min_sharpness=limit, blur_patience=patience))
    return st, crop


def _run_packet(st, crop, seconds=2.0):
    def scene(t):
        d = item(*SLOTS_1[0], SKU_A)
        return [type(d)(d.box, d.role, d.score, crop=crop, hint=d.hint)]

    st.run(seconds, scene)


def test_blurred_pictures_are_not_used_to_name_a_packet_that_has_sharp_ones():
    st = Stage(cfg=config(min_sharpness=40.0, blur_patience=60))
    _run_packet(st, _blurred_crop())
    [tr] = st.pipeline._items.confirmed()
    assert tr.extra["it"].voter.frames == 0 and st.pipeline.stats["blurry_skipped"] > 0
    _run_packet(st, _sharp_crop(), seconds=1.0)
    assert tr.extra["it"].voter.frames > 0


def test_a_packet_that_is_never_sharp_is_still_named_after_a_while():
    st = Stage(cfg=config(min_sharpness=40.0, blur_patience=3))
    _run_packet(st, _blurred_crop(), seconds=2.0)
    [tr] = st.pipeline._items.confirmed()
    assert tr.extra["it"].voter.frames > 0 and st.pipeline.stats["blurry_used_anyway"] > 0


def test_with_the_limit_off_every_picture_is_used():
    st = Stage()
    _run_packet(st, _blurred_crop(), seconds=1.0)
    [tr] = st.pipeline._items.confirmed()
    assert tr.extra["it"].voter.frames > 5 and "blurry_skipped" not in st.pipeline.stats


# ===================================================================== crowded pictures


def _two_packets(st, seconds=2.0, gap=0.02):
    """Two packets side by side, `gap` apart; the left one is looked at."""

    def scene(t):
        a = item(0.40, 0.5, SKU_A)
        b = item(0.40 + 0.08 + gap, 0.5, SKU_B)
        return [a, b]

    st.run(seconds, scene)


def test_a_packet_covered_by_a_neighbour_is_not_named_from_that_picture():
    st = Stage(cfg=config(max_crowding=0.3, crowd_patience=60))
    st.run(
        1.0,
        lambda t: [item(0.40, 0.5, SKU_A), item(0.43, 0.5, SKU_B)],  # boxes overlap a lot
    )
    assert st.pipeline.stats["crowded_skipped"] > 0
    assert all(tr.extra["it"].voter.frames == 0 for tr in st.pipeline._items.confirmed())


def test_packets_that_only_touch_are_named_as_usual():
    st = Stage(cfg=config(max_crowding=0.3, crowd_patience=60))
    st.run(1.0, lambda t: [item(0.30, 0.5, SKU_A), item(0.60, 0.5, SKU_B)])
    assert "crowded_skipped" not in st.pipeline.stats
    assert all(tr.extra["it"].voter.frames > 0 for tr in st.pipeline._items.confirmed())


def test_a_packet_that_is_never_alone_is_still_named_after_a_while():
    st = Stage(cfg=config(max_crowding=0.3, crowd_patience=2))
    st.run(2.0, lambda t: [item(0.40, 0.5, SKU_A), item(0.43, 0.5, SKU_B)])
    assert st.pipeline.stats["crowded_used_anyway"] > 0
    assert any(tr.extra["it"].voter.frames > 0 for tr in st.pipeline._items.confirmed())


# ===================================================================== lost on the way in


def _held_then_inside(st, *, gap=0.4, inside_sku=SKU_A, held_sku=SKU_A):
    """A packet is held by a hand outside the basket, its track vanishes for `gap` seconds, and a
    packet shows up inside the basket (a different place, so the tracker cannot join the two)."""
    st.run(3, lambda t: [])
    hand_pos = (0.30, 0.45)
    st.run(1.0, lambda t: [holder_box(*hand_pos), item(*hand_pos, held_sku)])
    st.run(gap, lambda t: [])
    hand = holder_box(TROLLEY[0], TROLLEY[1] - 0.1)
    st.run(2.5, lambda t: [hand, item(*TROLLEY, inside_sku)])


def test_a_packet_whose_track_was_lost_on_the_way_in_is_still_billed():
    st = Stage()
    _held_then_inside(st)
    adds = of(st, "cart_add")
    assert len(adds) == 1 and adds[0].get("sku_id") == str(SKU_A)
    assert st.pipeline.stats["rescued_from_outside"] == 1


def test_a_different_product_inside_is_not_explained_by_the_one_that_vanished():
    st = Stage()
    _held_then_inside(st, inside_sku=SKU_B)
    assert all("sku_id" not in a for a in of(st, "cart_add"))
    assert "rescued_from_outside" not in st.pipeline.stats


def test_a_packet_that_vanished_long_ago_does_not_explain_a_new_one_inside():
    st = Stage()
    _held_then_inside(st, gap=4.0)
    assert all("sku_id" not in a for a in of(st, "cart_add"))


def test_one_vanished_packet_explains_only_one_packet_inside():
    st = Stage()
    _held_then_inside(st)
    hand = holder_box(TROLLEY[0] + 0.05, TROLLEY[1] - 0.1)
    st.run(2.5, lambda t: [hand, item(TROLLEY[0] + 0.05, TROLLEY[1], SKU_A, w=0.04, h=0.06)])
    billed = [a for a in of(st, "cart_add") if "sku_id" in a]
    assert len(billed) == 1


def test_with_the_rule_switched_off_nothing_is_rescued():
    st = Stage(cfg=config(vanish_link_s=0.0))
    _held_then_inside(st)
    assert all("sku_id" not in a for a in of(st, "cart_add"))


def test_a_packet_carried_across_the_picture_counts_even_when_no_hand_was_found():
    st = Stage()
    st.run(3, lambda t: [])
    st.run(1.0, lambda t: [item(0.2 + 0.4 * t, 0.45, SKU_A)])  # carried far, hand not detected
    st.run(0.4, lambda t: [])
    hand = holder_box(TROLLEY[0], TROLLEY[1] - 0.1)
    st.run(2.5, lambda t: [hand, item(*TROLLEY, SKU_A)])
    billed = [a for a in of(st, "cart_add") if "sku_id" in a]
    assert len(billed) == 1 and st.pipeline.stats["rescued_from_outside"] == 1


def test_a_packet_that_only_stood_still_is_not_counted_as_carried():
    st = Stage()
    st.run(3, lambda t: [])
    st.run(1.0, lambda t: [item(0.30, 0.45, SKU_A)])  # never moved, no hand
    st.run(0.4, lambda t: [])
    hand = holder_box(TROLLEY[0], TROLLEY[1] - 0.1)
    st.run(2.5, lambda t: [hand, item(*TROLLEY, SKU_A)])
    assert all("sku_id" not in a for a in of(st, "cart_add"))


def test_a_packet_carried_in_during_the_first_seconds_is_not_taken_for_one_already_there():
    st = Stage()  # no quiet start: the packet is carried in while the camera is still warming up
    st.run(1.0, lambda t: [item(0.2 + 0.4 * t, 0.45, SKU_A)])
    st.run(0.3, lambda t: [])
    hand = holder_box(TROLLEY[0], TROLLEY[1] - 0.1)
    st.run(2.5, lambda t: [hand, item(*TROLLEY, SKU_A)])
    billed = [a for a in of(st, "cart_add") if "sku_id" in a]
    assert len(billed) == 1 and "trolley_baseline" not in st.pipeline.stats


def test_a_packet_lost_at_the_basket_rim_before_it_settled_explains_the_one_inside():
    st = Stage()
    st.run(3, lambda t: [])
    hand = holder_box(TROLLEY[0], TROLLEY[1] - 0.1)

    def arriving(t):  # carried across above the basket, then dipped into the opening
        x = 0.5 + 0.3 * min(1.0, t / 1.0)
        y = 0.45 + 0.18 * max(0.0, (t - 1.0) / 0.25)
        return [hand, item(x, y, SKU_A)]

    st.run(1.25, arriving)  # inside the opening for less than the time a move needs to count
    st.run(0.3, lambda t: [])
    st.run(2.5, lambda t: [hand, item(TROLLEY[0] + 0.04, TROLLEY[1], SKU_A)])
    billed = [a for a in of(st, "cart_add") if "sku_id" in a]
    assert len(billed) == 1 and st.pipeline.stats["rescued_from_outside"] == 1


def test_a_name_that_is_not_sure_enough_is_never_rescued_into_a_bill():
    st = Stage(cfg=config(vanish_min_confidence=0.999))
    _held_then_inside(st)
    assert all("sku_id" not in a for a in of(st, "cart_add"))
    assert st.pipeline.stats["rescue_not_sure_enough"] == 1


def _out_and_back_scene():
    leg_in = route((1.0, 3.0, SLOTS_1[2], TROLLEY))
    leg_out = route((6.0, 8.0, TROLLEY, OPEN_AIR))

    def scene(t):
        x, y = leg_in(t) if t < 5 else leg_out(t)
        carried = 1.0 <= t < 3.4 or 5.8 <= t < 9
        return [item(x, y, SKU_A)] + [holder_box(x, y)] * carried + lane1(2)

    return scene


def test_a_removal_that_names_the_product_that_was_billed_needs_less_certainty():
    st = Stage(cfg=config(remove_min_confidence=0.99))  # nothing outside is ever that sure
    settle(st)
    st.run(10, _out_and_back_scene())
    [rm] = of(st, "cart_remove")
    assert rm["sku_id"] == str(SKU_A)


def test_a_removal_naming_another_product_than_the_billed_one_still_needs_full_certainty():
    st = Stage(cfg=config(remove_min_confidence=0.99))
    settle(st)
    leg_in = route((1.0, 3.0, SLOTS_1[2], TROLLEY))
    leg_out = route((6.0, 8.0, TROLLEY, OPEN_AIR))

    def scene(t):
        x, y = leg_in(t) if t < 5 else leg_out(t)
        carried = 1.0 <= t < 3.4 or 5.8 <= t < 9
        sku = SKU_A if t < 6.2 else SKU_B
        return [item(x, y, sku)] + [holder_box(x, y)] * carried + lane1(2)

    st.run(10, scene)
    assert of(st, "cart_remove") == []


def test_a_packet_the_camera_is_hardly_sure_of_is_shown_as_unknown_not_by_a_name():
    st = Stage(calibrator=Calibrator([0.0, 1.0], [0.0, 0.4]))  # nothing is ever more than 0.4
    st.run(3, lambda t: [])
    hand = holder_box(TROLLEY[0], TROLLEY[1] - 0.1)
    st.run(3, lambda t: [hand, item(*TROLLEY, SKU_A)])
    lines = of(st, "cart_add")
    assert lines and all("guess_sku_id" not in a and "sku_id" not in a for a in lines)
