"""The measuring tools: they must report what happened, never flatter the camera."""

import json
import uuid

import cv2
import numpy as np
import pytest

from shelfledger.vision.calibrate import Calibrator, expected_calibration_error
from shelfledger.vision.embed import ColorGridEmbedder
from shelfledger.vision.evalkit import (
    EvalDataError,
    Fact,
    Track,
    compare_events,
    evaluate_recognition,
    facts_from_jsonl,
    fit_calibrator,
    make_tracks,
    photo_paths,
    wrong_photos,
)
from shelfledger.vision.gallery import Gallery
from shelfledger.vision.recognize import Recognizer
from tests.vision_images import packet, shot
from tests.vision_scene import IDENTITY, SKU_A, SKU_B, SKU_C, ranked

LANE = "aaaaaaaa-0000-4000-8000-000000000001"


def sure(truth, says, n=5, sim=0.95):
    return Track(truth, tuple(ranked(says, sim) for _ in range(n)))


# ===================================================================== recognition


def test_nothing_to_measure_gives_zeros():
    rep = evaluate_recognition([])
    assert rep.tracks == 0 and rep.top1_accuracy == 0.0 and rep.wrong_auto_count == 0


def test_confident_and_right():
    rep = evaluate_recognition([sure(SKU_A, SKU_A), sure(SKU_B, SKU_B)], calibrator=IDENTITY)
    assert (rep.tracks, rep.known, rep.unknown) == (2, 2, 0)
    assert rep.top1_accuracy == 1.0 and rep.auto_rate == 1.0 and rep.review_rate == 0.0
    assert rep.wrong_auto_count == 0 and rep.confusions == []


def test_confident_and_wrong_is_counted_and_named():
    rep = evaluate_recognition([sure(SKU_A, SKU_A), sure(SKU_A, SKU_B)], calibrator=IDENTITY)
    assert rep.top1_accuracy == 0.5
    assert rep.wrong_auto_count == 1 and rep.wrong_when_auto == 0.5
    assert rep.confusions == [(str(SKU_A), str(SKU_B), 1)]
    assert rep.worst_products[0][0] == str(SKU_A) and rep.worst_products[0][1] == 0.5


def test_without_a_calibrator_nothing_is_auto():
    rep = evaluate_recognition([sure(SKU_A, SKU_A)] * 3)
    assert rep.auto_rate == 0.0 and rep.top1_accuracy == 1.0 and rep.review_rate == 1.0


def test_a_confident_name_for_a_stranger_is_the_dangerous_case():
    rep = evaluate_recognition([sure(None, SKU_A)], calibrator=IDENTITY)
    assert rep.unknown == 1 and rep.unknown_named_rate == 1.0
    assert rep.unknown_auto_count == 1 and rep.auto_rate == 1.0


def test_a_stranger_the_camera_declines_to_name_is_a_success():
    weak = Track(None, tuple(ranked(SKU_A, 0.2, SKU_B, 0.1) for _ in range(5)))
    rep = evaluate_recognition([weak], calibrator=IDENTITY)
    assert rep.unknown_named_rate == 0.0 and rep.unknown_auto_count == 0
    assert rep.calibration_error == 0.0  # declining is not a confidence claim, so not "wrong"


def test_a_known_product_the_camera_cannot_name_is_a_miss_not_a_crash():
    nothing = Track(SKU_A, tuple(() for _ in range(5)))
    rep = evaluate_recognition([nothing], calibrator=IDENTITY)
    assert rep.top1_accuracy == 0.0 and rep.confusions == [(str(SKU_A), "unknown", 1)]


def test_worst_products_are_listed_worst_first():
    tracks = [sure(SKU_A, SKU_A)] * 3 + [sure(SKU_B, SKU_C)] * 3
    rep = evaluate_recognition(tracks, calibrator=IDENTITY)
    assert [p[0] for p in rep.worst_products] == [str(SKU_B), str(SKU_A)]


def test_the_report_is_plain_data():
    rep = evaluate_recognition([sure(SKU_A, SKU_A)], calibrator=IDENTITY)
    json.dumps(rep.as_dict())


def test_ece_basics():
    assert expected_calibration_error([], []) == 0.0
    assert expected_calibration_error([0.9] * 10, [True] * 9 + [False]) == pytest.approx(
        0.0, abs=0.06
    )
    assert expected_calibration_error([0.95] * 10, [False] * 10) > 0.9


def overconfident_tracks(n, seed):
    """Frames that look equally sure, but whose hit rate really is lower (a camera that
    overrates itself)."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        sim = float(rng.uniform(0.62, 0.97))
        right = rng.random() < max(0.05, (sim - 0.55) * 1.6)
        says = SKU_A if right else SKU_B
        out.append(sure(SKU_A, says, sim=sim))
    return out


def test_fitting_makes_the_confidence_honest_on_new_data():
    train, test = overconfident_tracks(600, 1), overconfident_tracks(600, 2)
    before = evaluate_recognition(test, calibrator=IDENTITY)
    cal = fit_calibrator(train)
    after = evaluate_recognition(test, calibrator=cal)
    assert before.calibration_error > 0.12
    assert after.calibration_error < before.calibration_error / 2
    assert after.calibration_error < 0.08
    assert after.wrong_auto_count <= before.wrong_auto_count


def test_a_fitted_curve_never_claims_certainty():
    cal = fit_calibrator([sure(SKU_A, SKU_A, sim=0.9 + i * 1e-4) for i in range(100)])
    assert max(cal(x / 100) for x in range(101)) <= 0.99


def test_unknown_products_that_get_named_teach_the_curve_to_distrust():
    right = [sure(SKU_A, SKU_A, sim=0.8 + (i % 10) * 0.01) for i in range(60)]
    strangers = [sure(None, SKU_A, sim=0.7 + (i % 10) * 0.01) for i in range(60)]
    cal = fit_calibrator(right + strangers)
    assert cal(0.74) < cal(0.85)  # lower raw score, lower trust


# ===================================================================== events


def at(t, kind, key, c=None):
    return Fact(t, kind, key, c)


def test_matching_events_are_right():
    truth = [at(10, "put_back", (LANE,)), at(20, "line_crossing", ("exit", "outbound"))]
    got = [at(11.5, "put_back", (LANE,)), at(19, "line_crossing", ("exit", "outbound"))]
    rep = compare_events(truth, got)
    assert rep.by_type["put_back"].right == 1 and rep.by_type["line_crossing"].right == 1
    assert rep.wrong_auto_bills == 0
    assert rep.by_type["put_back"].precision == rep.by_type["put_back"].recall == 1.0


def test_late_wrong_place_or_wrong_kind_is_not_a_match():
    truth = [at(10, "put_back", (LANE,))]
    for got in (
        at(14, "put_back", (LANE,)),  # too late (tolerance 3)
        at(10, "put_back", ("other",)),  # wrong rack
        at(10, "shelf_gone", (LANE,)),  # wrong kind
    ):
        rep = compare_events(truth, [got])
        assert sum(s.right for s in rep.by_type.values()) == 0
        assert rep.by_type["put_back"].missed == 1


def test_the_tolerance_can_be_changed_and_its_edge_is_inclusive():
    truth = [at(10, "put_back", (LANE,))]
    assert compare_events(truth, [at(13, "put_back", (LANE,))]).by_type["put_back"].right == 1
    assert compare_events(truth, [at(13.1, "put_back", (LANE,))]).by_type["put_back"].right == 0
    assert (
        compare_events(truth, [at(15, "put_back", (LANE,))], tolerance_s=5)
        .by_type["put_back"]
        .right
        == 1
    )


def test_one_true_event_cannot_be_claimed_twice():
    truth = [at(10, "put_back", (LANE,))]
    rep = compare_events(truth, [at(10, "put_back", (LANE,)), at(10.5, "put_back", (LANE,))])
    s = rep.by_type["put_back"]
    assert (s.right, s.invented, s.missed) == (1, 1, 0)
    assert s.precision == 0.5 and s.recall == 1.0


def test_the_nearest_true_event_is_used():
    truth = [at(10, "put_back", (LANE,)), at(12, "put_back", (LANE,))]
    rep = compare_events(truth, [at(11.9, "put_back", (LANE,)), at(10.1, "put_back", (LANE,))])
    s = rep.by_type["put_back"]
    assert (s.right, s.invented, s.missed) == (2, 0, 0)


def test_misses_and_inventions():
    rep = compare_events([at(1, "put_back", (LANE,))], [at(50, "shelf_gone", (LANE, "x"))])
    assert rep.by_type["put_back"].missed == 1 and rep.by_type["shelf_gone"].invented == 1
    assert rep.by_type["put_back"].recall == 0.0 and rep.by_type["shelf_gone"].precision == 0.0


def test_empty_on_both_sides_is_perfect_not_a_crash():
    rep = compare_events([], [])
    assert all(s.precision == s.recall == 1.0 for s in rep.by_type.values())


def add(t, sku, c, trolley=7):
    return at(t, "cart_add", (trolley, sku), c)


def test_a_sure_add_of_the_wrong_product_is_an_unsafe_bill():
    rep = compare_events([add(5, "A", 0.95)], [add(5, "B", 0.92)])
    assert rep.wrong_auto_bills == 1


def test_an_unsure_wrong_add_goes_to_review_and_is_not_unsafe():
    rep = compare_events([add(5, "A", None)], [add(5, "B", 0.6)])
    assert rep.wrong_auto_bills == 0 and rep.by_type["cart_add"].invented == 1


def test_a_sure_add_when_nothing_was_taken_is_an_unsafe_bill():
    assert compare_events([], [add(5, "A", 0.99)]).wrong_auto_bills == 1


def test_a_sure_double_bill_is_an_unsafe_bill():
    rep = compare_events([add(5, "A", None)], [add(5, "A", 0.95), add(6, "A", 0.95)])
    assert rep.wrong_auto_bills == 1 and rep.by_type["cart_add"].right == 1


def test_the_unsafe_line_is_exactly_the_auto_bill_line():
    for c, expect in [(0.849, 0), (0.85, 1)]:
        assert compare_events([], [add(5, "A", c)]).wrong_auto_bills == expect


def test_a_correct_sure_add_is_safe():
    assert compare_events([add(5, "A", None)], [add(5, "A", 0.95)]).wrong_auto_bills == 0


def test_the_guess_names_the_key_of_an_unnamed_add():
    from shelfledger.vision.evalkit import _key

    assert _key({"type": "cart_add", "trolley_no": 7, "sku_id": None, "guess_sku_id": "G"}) == (
        7,
        "G",
    )
    assert _key({"type": "shelf_count", "lane_id": "L", "count_before": 3, "count_after": 2}) == (
        "L",
        -1,
    )


def test_event_report_is_plain_data():
    rep = compare_events([add(5, "A", None)], [add(5, "A", 0.95)])
    d = rep.as_dict()
    json.dumps(d)
    assert d["by_type"]["cart_add"]["precision"] == 1.0 and d["wrong_auto_bills"] == 0


# ===================================================================== reading result files


def write(tmp_path, *lines):
    p = tmp_path / "f.jsonl"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def row(t, **payload):
    return json.dumps({"t": t, "payload": payload})


def test_both_file_shapes_are_read_and_other_events_are_skipped(tmp_path):
    p = write(
        tmp_path,
        row(1.5, type="put_back", lane_id=LANE, quantity=1),
        json.dumps({"t": 2, "type": "line_crossing", "line": "exit", "direction": "outbound"}),
        row(3, type="track_open"),
        "",
        row(4, type="cart_add", trolley_no=7, sku_id="A", quantity=1, confidence=0.9),
    )
    facts = facts_from_jsonl(p)
    assert [(f.t, f.type) for f in facts] == [
        (1.5, "put_back"),
        (2.0, "line_crossing"),
        (4.0, "cart_add"),
    ]
    assert facts[2].confidence == 0.9 and facts[2].key == (7, "A")


@pytest.mark.parametrize(
    ("line", "needle"),
    [
        ("not json at all SECRET", "not valid JSON"),
        ("[1, 2]", "JSON object"),
        ('"text"', "JSON object"),
        (json.dumps({"payload": "x"}), "payload"),
        (row(None, type="put_back", lane_id=LANE), "'t'"),
        (json.dumps({"payload": {"type": "put_back"}}), "'t'"),
        ('{"t": NaN, "payload": {"type": "put_back"}}', "'t'"),
        ('{"t": Infinity, "payload": {"type": "put_back"}}', "'t'"),
        ('{"t": true, "payload": {"type": "put_back"}}', "'t'"),
        ('{"t": "5", "payload": {"type": "put_back"}}', "'t'"),
        (row(1, type="cart_add", trolley_no=7, sku_id="A", confidence=2), "confidence"),
        (row(1, type="cart_add", trolley_no=7, sku_id="A", confidence="high"), "confidence"),
        (row(1, type="cart_add", trolley_no=7, sku_id="A", confidence=True), "confidence"),
        (row(1, type="shelf_count", lane_id=LANE, count_before=3), "counts"),
        (row(1, type="shelf_count", lane_id=LANE, count_before=3, count_after=2.5), "counts"),
        (row(1, type="shelf_count", lane_id=LANE, count_before=True, count_after=2), "counts"),
    ],
)
def test_a_bad_line_stops_the_read_and_names_the_line_not_its_contents(tmp_path, line, needle):
    p = write(tmp_path, row(1, type="put_back", lane_id=LANE), line)
    with pytest.raises(EvalDataError, match=r"Line 2") as err:
        facts_from_jsonl(p)
    assert needle in str(err.value) and "SECRET" not in str(err.value)


def test_a_binary_file_is_an_error_not_a_crash(tmp_path):
    p = tmp_path / "f.jsonl"
    p.write_bytes(b"\xff\xfe\x00\x01garbage")
    with pytest.raises(EvalDataError):
        facts_from_jsonl(p)


def test_the_read_has_a_line_limit(tmp_path):
    p = write(tmp_path, *[row(i, type="put_back", lane_id=LANE) for i in range(10)])
    assert len(facts_from_jsonl(p, limit=4)) == 4


def test_a_missing_file_is_an_os_error_the_cli_reports(tmp_path):
    with pytest.raises(OSError):
        facts_from_jsonl(tmp_path / "nope.jsonl")


# ===================================================================== photo folders


EMB = ColorGridEmbedder()


def make_shop(tmp_path, skus, n=12, seed=0):
    rng = np.random.default_rng(seed)
    for i, sku in enumerate(skus):
        d = tmp_path / str(sku)
        d.mkdir()
        for k in range(n):
            cv2.imwrite(str(d / f"{k}.png"), shot(packet(100 + i), rng))
    return tmp_path


def gallery_for(skus):
    g = Gallery(EMB.name, EMB.dim)
    for i, sku in enumerate(skus):
        g.add(sku, EMB.embed([packet(100 + i)]))
    return g


def test_photo_paths_only_lists_pictures_in_order(tmp_path):
    for name in ["b.png", "a.JPG", "c.txt", "d.jpeg", "e.bmp"]:
        (tmp_path / name).write_bytes(b"x")
    (tmp_path / "sub.png").mkdir()
    assert [p.name for p in photo_paths(tmp_path)] == [
        "a.JPG",
        "b.png",
        "d.jpeg",
        "e.bmp",
        "sub.png",
    ]


def test_tracks_are_made_from_folders_named_by_product(tmp_path):
    skus = [uuid.uuid4(), uuid.uuid4()]
    root = make_shop(tmp_path, skus)
    (root / "notes").mkdir()  # not a product folder: skipped
    (root / "notes" / "x.png").write_bytes(b"x")
    (root / "empty").mkdir()
    rec = Recognizer(EMB, gallery_for(skus))
    tracks = make_tracks(root, rec, frames_per_track=4, tracks_per_product=10)
    assert len(tracks) == 20
    assert {t.truth for t in tracks} == set(skus)
    assert all(len(t.frames) == 4 for t in tracks)


def test_the_unknown_folder_is_the_strangers(tmp_path):
    skus = [uuid.uuid4()]
    root = make_shop(tmp_path, skus)
    (root / "_unknown").mkdir()
    cv2.imwrite(str(root / "_unknown" / "a.png"), packet(999))
    tracks = make_tracks(root, Recognizer(EMB, gallery_for(skus)), tracks_per_product=3)
    assert sum(t.truth is None for t in tracks) == 3


def test_a_broken_picture_is_skipped(tmp_path):
    skus = [uuid.uuid4()]
    root = make_shop(tmp_path, skus, n=4)
    (root / str(skus[0]) / "broken.png").write_bytes(b"not a png")
    tracks = make_tracks(root, Recognizer(EMB, gallery_for(skus)), tracks_per_product=5)
    assert len(tracks) == 5


def test_the_same_seed_gives_the_same_tracks(tmp_path):
    skus = [uuid.uuid4(), uuid.uuid4()]
    root = make_shop(tmp_path, skus)
    rec = Recognizer(EMB, gallery_for(skus))
    a = make_tracks(root, rec, seed=5)
    b = make_tracks(root, rec, seed=5)
    c = make_tracks(root, rec, seed=6)
    assert a == b and a != c


def test_the_baseline_end_to_end_on_made_up_packets_is_measured_not_assumed(tmp_path):
    skus = [uuid.uuid4() for _ in range(4)]
    root = make_shop(tmp_path, skus, n=20)
    rec = Recognizer(EMB, gallery_for(skus))
    tracks = make_tracks(root, rec, tracks_per_product=30)
    cal = fit_calibrator(tracks)
    rep = evaluate_recognition(tracks, calibrator=cal)
    # On these easy made-up packets the baseline separates products; this checks the plumbing and
    # that the numbers hang together, not that a real shelf will score this well.
    assert rep.top1_accuracy > 0.9
    assert rep.calibration_error < 0.1


def test_identity_calibrator_is_what_the_other_tests_assume():
    assert isinstance(IDENTITY, Calibrator) and IDENTITY(1.0) == pytest.approx(0.99)


def test_the_wrongly_named_photos_are_found_one_by_one(tmp_path):
    skus = [uuid.uuid4(), uuid.uuid4()]
    root = make_shop(tmp_path, skus, n=4)
    right, totals = wrong_photos(root, Recognizer(EMB, gallery_for(skus)))
    assert right == [] and totals == {skus[0]: 4, skus[1]: 4}
    swapped, _ = wrong_photos(root, Recognizer(EMB, gallery_for(skus[::-1])))
    assert len(swapped) == 8
    assert {w["guess"] for w in swapped if w["truth"] == skus[0]} == {skus[1]}
    assert all(w["path"].is_file() for w in swapped)
