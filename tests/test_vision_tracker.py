"""Following boxes from frame to frame."""

import pytest

from shelfledger.vision.tracker import MAX_DETECTIONS, Tracker
from shelfledger.vision.types import Box, Detection


def det(x, y=0.1, w=0.1, h=0.1, score=0.9):
    return Detection(Box(x, y, x + w, y + h), "item", score)


def tracker(**kw):
    args = {"iou_min": 0.2, "gate_diagonals": 0.6, "max_age_s": 0.8, "min_hits": 3}
    args.update(kw)
    return Tracker(**args)


def test_a_box_becomes_a_track_after_min_hits_and_keeps_its_number():
    t = tracker()
    ids = []
    for i in range(8):
        u = t.update(i * 0.1, [det(0.1 + 0.01 * i)])
        ids.append([x.id for x in u.seen])
    assert ids[:2] == [[], []] and ids[2] == [1] and all(x == [1] for x in ids[2:])


def test_born_is_reported_once_at_the_moment_of_confirmation():
    t = tracker()
    born = [[x.id for x in t.update(i * 0.1, [det(0.2)]).born] for i in range(6)]
    assert born == [[], [], [1], [], [], []]


def test_a_flicker_never_becomes_a_track():
    t = tracker()
    t.update(0.0, [det(0.5)])
    u = t.update(0.1, [])
    assert t.tracks == [] and u.lost == [] and u.born == []  # dropped silently, never reported


def test_a_track_coasts_through_a_short_gap_and_is_lost_after_max_age():
    t = tracker()
    for i in range(4):
        t.update(i * 0.1, [det(0.2)])
    for i in range(4, 10):  # 0.6 s missing: still held
        assert t.update(i * 0.1, []).lost == []
    assert len(t.confirmed()) == 1
    u = t.update(1.3, [])  # 1.0 s since last seen: given up
    assert [x.id for x in u.lost] == [1] and t.tracks == []


def test_the_same_track_picks_up_again_after_a_gap():
    t = tracker()
    for i in range(4):
        t.update(i * 0.1, [det(0.2)])
    t.update(0.5, [])
    u = t.update(0.6, [det(0.21)])
    assert [x.id for x in u.seen] == [1]


def test_two_boxes_side_by_side_keep_their_own_numbers():
    t = tracker()
    for i in range(10):
        u = t.update(i * 0.1, [det(0.1), det(0.4)])
    assert sorted(x.id for x in u.seen) == [1, 2]
    assert {x.id: round(x.box.x1, 1) for x in u.seen} == {1: 0.1, 2: 0.4}


def test_two_boxes_that_cross_paths_do_not_swap_when_one_is_fast():
    t = tracker()
    for i in range(6):
        t.update(i * 0.1, [det(0.1, 0.1), det(0.1, 0.5)])
    # the lower one moves right quickly while the upper one stays
    for i in range(6, 12):
        u = t.update(i * 0.1, [det(0.1, 0.1), det(0.1 + 0.05 * (i - 5), 0.5)])
    by_id = {x.id: x.box for x in u.seen}
    assert by_id[1].y1 == pytest.approx(0.1) and by_id[2].y1 == pytest.approx(0.5)


def test_a_sudden_jump_is_followed_by_centre_distance_when_overlap_is_too_small():
    t = tracker()
    for i in range(4):
        t.update(i * 0.1, [det(0.10, w=0.04, h=0.04)])  # standing still
    # moves 3/4 of its own width: overlap (IoU 0.14) is below the limit, but the centres are close
    u = t.update(0.4, [det(0.13, w=0.04, h=0.04)])
    assert [x.id for x in u.seen] == [1]
    # a jump of several widths is somebody else
    u = t.update(0.5, [det(0.40, w=0.04, h=0.04)])
    assert [x.id for x in u.seen] == []


def test_far_away_new_box_is_a_new_track():
    t = tracker()
    for i in range(4):
        t.update(i * 0.1, [det(0.1)])
    for i in range(4, 8):
        u = t.update(i * 0.1, [det(0.1), det(0.8, 0.8)])
    assert sorted(x.id for x in u.seen) == [1, 2]


def test_velocity_is_estimated_and_used_to_predict():
    t = tracker()
    for i in range(6):
        t.update(i * 0.1, [det(0.1 + 0.05 * i)])
    tr = t.confirmed()[0]
    assert tr.vx == pytest.approx(0.5, rel=0.3)
    ahead = tr.predicted(0.5 + 0.2)
    assert ahead.x1 > tr.box.x1


def test_a_clock_that_steps_back_does_not_run_the_tracker_backwards():
    t = tracker()
    for i in range(4):
        t.update(10 + i * 0.1, [det(0.2)])
    u = t.update(5.0, [det(0.2)])  # the camera's clock was corrected
    assert [x.id for x in u.seen] == [1]


def test_a_flood_of_boxes_is_capped_and_the_best_are_kept():
    t = tracker()
    flood = [det((i % 90) / 100, (i // 90) / 100, 0.01, 0.01, score=i / 5000) for i in range(2000)]
    u = t.update(0.0, flood)
    assert len(t.tracks) <= MAX_DETECTIONS and u.seen == []
    best = max(t.tracks, key=lambda x: x.score)
    assert best.score == pytest.approx(1999 / 5000)


def test_first_box_remembers_where_it_started():
    t = tracker()
    for i in range(5):
        t.update(i * 0.1, [det(0.1 + 0.03 * i)])
    tr = t.confirmed()[0]
    assert tr.first_box.x1 == pytest.approx(0.1) and tr.box.x1 == pytest.approx(0.22)


def test_when_nothing_overlaps_the_nearest_detection_wins():
    t = tracker(gate_diagonals=5.0)  # both detections are inside every track's reach
    for i in range(4):
        t.update(i * 0.1, [det(0.10), det(0.50)])
    first, second = sorted(t.tracks, key=lambda x: x.box.x1)
    u = t.update(0.4, [det(0.65), det(0.25)])  # listed far one first; neither overlaps a track
    assert {x.id: x.box.x1 for x in u.seen} == {first.id: 0.25, second.id: 0.65}
