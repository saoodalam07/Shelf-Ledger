"""Embedders, the product gallery, calibration and the frame-by-frame vote."""

import hashlib
import json
import uuid

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper

from shelfledger.vision.calibrate import (
    MAX_CONFIDENCE,
    CalibrationError,
    Calibrator,
    expected_calibration_error,
)
from shelfledger.vision.config import Tuning
from shelfledger.vision.embed import ColorGridEmbedder, EmbedError, OnnxEmbedder, check_crop
from shelfledger.vision.gallery import Gallery, GalleryError
from shelfledger.vision.recognize import REPORT_FLOOR, Recognizer, Voter
from tests.vision_images import packet, shot

EMB = ColorGridEmbedder()


def unit_vectors(n, dim=EMB.dim, seed=0):
    v = np.random.default_rng(seed).normal(size=(n, dim)).astype(np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


# --------------------------------------------------------------------------------- embedder


def test_embeddings_are_unit_length_and_repeatable():
    crops = [packet(1), packet(2)]
    a, b = EMB.embed(crops), EMB.embed(crops)
    assert a.shape == (2, EMB.dim) and a.dtype == np.float32
    assert np.allclose(np.linalg.norm(a, axis=1), 1.0, atol=1e-5)
    assert np.array_equal(a, b)
    assert EMB.embed([]).shape == (0, EMB.dim)


def test_same_packet_in_other_light_is_closer_than_another_packet():
    rng = np.random.default_rng(3)
    base = packet(10)
    darker = np.clip(base.astype(np.float32) * 0.7, 0, 255).astype(np.uint8)
    other = packet(11)
    e = EMB.embed([base, darker, other])
    assert e[0] @ e[1] > 0.85 > e[0] @ e[2]
    assert e[0] @ e[1] > e[0] @ e[2] + 0.2
    del rng


@pytest.mark.parametrize(
    "bad",
    [
        None,
        "picture",
        np.zeros((50, 50), np.uint8),
        np.zeros((50, 50, 3), np.float32),
        np.zeros((50, 50, 4), np.uint8),
        np.zeros((2, 50, 3), np.uint8),
        np.zeros((50, 5000, 3), np.uint8),
    ],
)
def test_embedder_refuses_unusable_crops(bad):
    with pytest.raises(EmbedError):
        EMB.embed([bad])
    with pytest.raises(EmbedError):
        check_crop(bad)


def test_plain_grey_and_black_crops_do_not_break_it():
    out = EMB.embed([np.zeros((40, 40, 3), np.uint8), np.full((40, 40, 3), 128, np.uint8)])
    assert np.isfinite(out).all()


def build_gallery(n=30, shots=5, seed=1, family=None):
    rng = np.random.default_rng(seed)
    skus = [uuid.uuid4() for _ in range(n)]
    bases = [packet(i) if family is None else packet(family, i) for i in range(n)]
    g = Gallery(EMB.name, EMB.dim)
    for sku, base in zip(skus, bases, strict=True):
        g.add(sku, EMB.embed([shot(base, rng) for _ in range(shots)]))
    return g, skus, bases


def test_baseline_names_thirty_different_packets_correctly():
    g, skus, bases = build_gallery()
    rng = np.random.default_rng(99)
    right = total = 0
    for sku, base in zip(skus, bases, strict=True):
        for _ in range(10):
            best = g.match(EMB.embed([shot(base, rng)])[0])[0]
            right += best[0] == sku
            total += 1
    assert right / total >= 0.97


def test_packets_never_enrolled_look_less_like_the_gallery_than_enrolled_ones():
    """The similarity alone cannot reject a stranger in a big gallery (that is what calibration
    and the margin are for), but it must still separate the two groups clearly."""
    g, skus, bases = build_gallery()
    rng = np.random.default_rng(7)
    strangers = [g.match(EMB.embed([shot(packet(500 + i), rng)])[0])[0][1] for i in range(40)]
    known = [g.match(EMB.embed([shot(b, rng)])[0])[0][1] for b in bases]
    assert np.mean(known) - np.mean(strangers) > 0.2


# ------------------------------------------------------------------------------ ONNX embedder


def tiny_embedding_model(path, size=32):
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [None, 3, size, size])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [None, 48])
    pool = helper.make_node(
        "AveragePool",
        ["x"],
        ["p"],
        kernel_shape=[size // 4, size // 4],
        strides=[size // 4, size // 4],
    )
    flat = helper.make_node("Flatten", ["p"], ["y"], axis=1)
    graph = helper.make_graph([pool, flat], "emb", [x], [y])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.save(model, str(path))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_onnx_embedder_runs_and_is_pinned(tmp_path):
    path = tmp_path / "emb.onnx"
    digest = tiny_embedding_model(path)
    emb = OnnxEmbedder(path, sha256=digest, size=32)
    assert emb.dim == 48 and emb.name.startswith("onnx-")
    out = emb.embed([packet(1), packet(2), packet(3)])
    assert out.shape == (3, 48) and np.allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-4)
    assert emb.embed([]).shape == (0, 48)
    with pytest.raises(EmbedError, match="pinned"):
        OnnxEmbedder(path, sha256="0" * 64, size=32)
    path.write_bytes(path.read_bytes() + b"\x00")  # a swapped file is refused
    with pytest.raises(EmbedError, match="pinned"):
        OnnxEmbedder(path, sha256=digest, size=32)


def test_onnx_embedder_refuses_unusable_settings(tmp_path):
    path = tmp_path / "emb.onnx"
    digest = tiny_embedding_model(path)
    with pytest.raises(EmbedError):
        OnnxEmbedder(path, sha256=digest, size=4)
    with pytest.raises(EmbedError):
        OnnxEmbedder(path, sha256=digest, size=32, batch=0)


# --------------------------------------------------------------------------------- gallery


def test_match_gives_best_exemplar_per_product_highest_first():
    g = Gallery("t", 4)
    a, b = uuid.uuid4(), uuid.uuid4()
    g.add(a, np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float32))
    g.add(b, np.array([[0, 0, 1, 0]], np.float32))
    q = np.array([0.8, 0.6, 0, 0], np.float32)
    ranked = g.match(q)
    assert [s for s, _ in ranked] == [a, b]
    assert ranked[0][1] == pytest.approx(0.8) and ranked[1][1] == pytest.approx(0.0)
    assert g.match(q, top=1) == ranked[:1]
    assert g.counts() == {a: 2, b: 1} and set(g.skus()) == {a, b}


def test_an_empty_gallery_matches_nothing():
    assert Gallery("t", 4).match(np.ones(4, np.float32) / 2) == []


def test_gallery_refuses_bad_embeddings():
    g = Gallery("t", 4)
    sku = uuid.uuid4()
    with pytest.raises(GalleryError):
        g.add(sku, np.ones((1, 3), np.float32))  # wrong size
    with pytest.raises(GalleryError):
        g.add(sku, np.ones((1, 4), np.float32))  # not unit length
    with pytest.raises(GalleryError):
        g.add(sku, np.array([[np.nan, 0, 0, 1]], np.float32))
    with pytest.raises(GalleryError):
        g.match(np.ones(3, np.float32))
    with pytest.raises(GalleryError):
        Gallery("t", 0)


def test_gallery_roundtrip_and_digest(tmp_path):
    g, skus, _ = build_gallery(n=4, shots=3)
    path = tmp_path / "g.npz"
    digest = g.save(path)
    assert digest == hashlib.sha256(path.read_bytes()).hexdigest()
    assert (tmp_path / "g.npz.sha256").read_text().strip() == digest
    loaded = Gallery.load(path, embedder_name=EMB.name)
    assert loaded.counts() == g.counts() and loaded.dim == g.dim
    q = EMB.embed([packet(2)])[0]
    assert loaded.match(q) == g.match(q)
    Gallery.load(path, sha256=digest.upper())  # an explicit pin works too


def test_a_changed_gallery_is_refused(tmp_path):
    g, _, _ = build_gallery(n=3, shots=2)
    path = tmp_path / "g.npz"
    g.save(path)
    raw = bytearray(path.read_bytes())
    raw[len(raw) // 2] ^= 0xFF
    path.write_bytes(bytes(raw))
    with pytest.raises(GalleryError, match="SHA-256"):
        Gallery.load(path)


def test_gallery_needs_something_to_check_against(tmp_path):
    g, _, _ = build_gallery(n=2, shots=2)
    path = tmp_path / "g.npz"
    g.save(path)
    (tmp_path / "g.npz.sha256").unlink()
    with pytest.raises(GalleryError, match="No SHA-256"):
        Gallery.load(path)
    Gallery.load(path, sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def test_gallery_from_another_embedder_is_refused(tmp_path):
    g, _, _ = build_gallery(n=2, shots=2)
    path = tmp_path / "g.npz"
    g.save(path)
    with pytest.raises(GalleryError, match="different embedder"):
        Gallery.load(path, embedder_name="something-else")


def test_missing_and_damaged_gallery_files(tmp_path):
    with pytest.raises(GalleryError, match="cannot be read"):
        Gallery.load(tmp_path / "none.npz", sha256="0" * 64)
    junk = tmp_path / "junk.npz"
    junk.write_bytes(b"not a numpy file")
    with pytest.raises(GalleryError, match="damaged"):
        Gallery.load(junk, sha256=hashlib.sha256(junk.read_bytes()).hexdigest())


def test_a_gallery_cannot_smuggle_python_objects(tmp_path):
    path = tmp_path / "evil.npz"
    np.savez(
        path,
        emb=np.array([object()], dtype=object),
        sku=np.array(["x"]),
        meta=np.array("{}"),
    )
    with pytest.raises(GalleryError):
        Gallery.load(path, sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def test_a_gallery_with_unit_length_violated_is_refused(tmp_path):
    path = tmp_path / "bad.npz"
    meta = json.dumps({"format": 1, "embedder": "t", "dim": 4})
    np.savez(
        path,
        emb=np.full((1, 4), 5.0, np.float32),
        sku=np.array([str(uuid.uuid4())]),
        meta=np.array(meta),
    )
    with pytest.raises(GalleryError):
        Gallery.load(path, sha256=hashlib.sha256(path.read_bytes()).hexdigest())


# ------------------------------------------------------------------------------ calibration


def test_calibrator_is_monotone_bounded_and_never_certain():
    cal = Calibrator([0.0, 0.5, 1.0], [0.1, 0.6, 1.0])
    assert cal(0.0) == pytest.approx(0.1) and cal(0.25) == pytest.approx(0.35)
    assert cal(1.0) == MAX_CONFIDENCE  # no camera is ever 100% sure
    assert cal(-3) == pytest.approx(0.1) and cal(7) == MAX_CONFIDENCE
    values = [cal(x / 100) for x in range(101)]
    assert values == sorted(values)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), None, "0.5"])
def test_calibrator_answers_zero_to_nonsense(bad):
    assert Calibrator([0, 1], [0, 1])(bad) == 0.0


@pytest.mark.parametrize(
    "xs,ys",
    [
        ([0.0], [0.0]),
        ([0.0, 0.5, 0.5], [0.0, 0.5, 0.6]),
        ([0.0, 1.0], [0.9, 0.1]),
        ([0.0, 1.0], [0.0, 1.5]),
        ([0.0, 1.5], [0.0, 1.0]),
        ([0.0, float("nan")], [0.0, 1.0]),
        ([0.0, 1.0], [0.0]),
    ],
)
def test_calibrator_refuses_impossible_curves(xs, ys):
    with pytest.raises(CalibrationError):
        Calibrator(xs, ys)


def test_calibrator_learns_the_true_hit_rate():
    rng = np.random.default_rng(0)
    raw = rng.uniform(0, 1, 4000)
    truth = rng.uniform(0, 1, 4000) < raw**2  # the camera is over-confident: raw 0.9 hits 81%
    cal = Calibrator.fit(raw, truth)
    assert cal(0.9) == pytest.approx(0.81, abs=0.07)
    assert cal(0.5) == pytest.approx(0.25, abs=0.08)
    before = expected_calibration_error(raw, truth)
    after = expected_calibration_error([cal(x) for x in raw], truth)
    assert after < before / 2 and after < 0.03


def test_a_perfect_sample_is_still_not_certain():
    raw = np.linspace(0, 1, 200)
    cal = Calibrator.fit(raw, np.ones(200, dtype=bool))
    assert cal(0.99) < 1.0 and cal(0.99) <= MAX_CONFIDENCE


def test_calibrator_needs_enough_examples_and_valid_labels():
    with pytest.raises(CalibrationError):
        Calibrator.fit([0.1] * 10, [True] * 10)
    with pytest.raises(CalibrationError):
        Calibrator.fit([0.1] * 100, [2] * 100)
    with pytest.raises(CalibrationError):
        Calibrator.fit([float("nan")] * 100, [True] * 100)


def test_calibrator_files(tmp_path):
    cal = Calibrator([0.0, 0.5, 1.0], [0.0, 0.4, 0.9])
    path = tmp_path / "c.json"
    cal.save(path)
    assert Calibrator.load(path)(0.5) == pytest.approx(0.4)
    for text in [
        "",
        "{",
        "[]",
        '{"version": 2, "x": [0,1], "y": [0,1]}',
        '{"version": 1, "x": [0,1], "y": [0,1], "extra": 1}',
        '{"version": 1, "x": [0,NaN], "y": [0,1]}',
        '{"version": 1, "x": [1,0], "y": [0,1]}',
    ]:
        path.write_text(text)
        with pytest.raises(CalibrationError):
            Calibrator.load(path)
    with pytest.raises(CalibrationError):
        Calibrator.load(tmp_path / "missing.json")


def test_error_measure():
    assert expected_calibration_error([], []) == 0.0
    assert expected_calibration_error([0.9] * 10, [True] * 9 + [False]) == pytest.approx(0.0)
    assert expected_calibration_error([0.9] * 10, [False] * 10) == pytest.approx(0.9)


# ---------------------------------------------------------------------------------- voting

A, B, C = (uuid.uuid4() for _ in range(3))


def frame(sku, sim=0.95, other=C, other_sim=0.40):
    return ((sku, sim), (other, other_sim))


def vote(frames, *, calibrator=None, **tuning):
    v = Voter(Tuning(**tuning), calibrator)
    for f in frames:
        v.add(f)
    return v.decide()


IDENT = Calibrator([0.0, 1.0], [0.0, 0.99])


def test_many_clear_frames_give_high_confidence():
    d = vote([frame(A)] * 8, calibrator=IDENT)
    assert d.sku_id == A and d.guess_sku_id == A and d.confidence > 0.85 and d.frames == 8


def test_one_frame_alone_is_never_enough_to_bill():
    d = vote([frame(A, 0.99, other_sim=0.1)], calibrator=IDENT)
    assert d.sku_id == A and d.confidence < 0.6


def test_confidence_grows_with_the_number_of_agreeing_frames():
    c = [vote([frame(A)] * n, calibrator=IDENT).confidence for n in (1, 2, 3, 5, 8)]
    assert c == sorted(c) and c[0] < c[-1]


def test_frames_that_disagree_lower_confidence():
    clean = vote([frame(A)] * 6, calibrator=IDENT).confidence
    mixed = vote([frame(A)] * 4 + [frame(B)] * 2, calibrator=IDENT).confidence
    assert mixed < clean * 0.8


def test_frames_that_say_dont_know_lower_confidence_and_a_majority_of_them_wins():
    unsure = ((A, 0.40), (B, 0.30))  # below the similarity floor
    clean = vote([frame(A)] * 6, calibrator=IDENT).confidence
    half = vote([frame(A)] * 3 + [unsure] * 3, calibrator=IDENT).confidence
    assert half < clean * 0.7
    nothing = vote([unsure] * 6, calibrator=IDENT)
    assert nothing.sku_id is None and nothing.guess_sku_id is None and nothing.confidence == 0.0
    assert nothing.frames == 6


def test_a_look_alike_runner_up_lowers_confidence():
    clear = vote([frame(A, 0.95, B, 0.40)] * 6, calibrator=IDENT).confidence
    close = vote([frame(A, 0.95, B, 0.93)] * 6, calibrator=IDENT).confidence
    assert close < clear * 0.5


def test_without_a_calibrator_nothing_can_reach_the_auto_bill_level():
    d = vote([frame(A, 1.0, other_sim=0.0)] * 40)
    assert d.confidence <= Tuning().uncalibrated_cap < 0.85
    assert d.sku_id == A  # still named, so the cashier gets a Medium line, not an Unknown one


def test_below_the_report_floor_there_is_a_guess_but_no_name():
    cal = Calibrator([0.0, 1.0], [0.0, 0.2])
    d = vote([frame(A)] * 6, calibrator=cal)
    assert d.sku_id is None and d.guess_sku_id == A and 0 < d.confidence < REPORT_FLOOR


def test_tie_goes_the_same_way_every_time():
    first = vote([frame(A, 0.9), frame(B, 0.9)] * 3, calibrator=IDENT)
    again = vote([frame(A, 0.9), frame(B, 0.9)] * 3, calibrator=IDENT)
    assert first == again


def test_an_empty_ranking_counts_as_a_frame_that_said_nothing():
    d = vote([frame(A)] * 3 + [()] * 3, calibrator=IDENT)
    assert d.frames == 6 and d.confidence < vote([frame(A)] * 3, calibrator=IDENT).confidence
    assert vote([]).sku_id is None


def test_the_vote_keeps_numbers_not_pictures():
    v = Voter(Tuning())
    for _ in range(1000):
        v.add(frame(A))
    assert len(v._tally) == 1 and v.frames == 1000


def test_recognizer_checks_the_gallery_matches_the_embedder():
    with pytest.raises(ValueError):
        Recognizer(EMB, Gallery("other", EMB.dim))
    with pytest.raises(ValueError):
        Recognizer(EMB, Gallery(EMB.name, 8))


def test_recognizer_end_to_end_on_pictures():
    g, skus, bases = build_gallery(n=6, shots=4)
    rec = Recognizer(EMB, g)
    rng = np.random.default_rng(5)
    results = rec.recognize([shot(b, rng) for b in bases])
    assert [r[0][0] for r in results] == skus
    assert rec.recognize([]) == []


def test_no_confidence_is_ever_certain():
    assert MAX_CONFIDENCE == 0.99
    assert Calibrator([0.0, 1.0], [0.0, 1.0])(1.0) == 0.99


def test_a_perfect_record_in_a_small_sample_is_not_called_certain():
    cal = Calibrator.fit([0.5 + i / 300 for i in range(100)], [True] * 100, min_bucket=20)
    # 20 right out of 20 says "about 95%", not "100%"
    assert cal(0.7) == pytest.approx(21 / 22, abs=1e-6)
    assert cal(0.7) < 0.96


def test_a_blank_embedding_stays_blank_instead_of_dividing_by_zero():
    from shelfledger.vision.embed import unit

    out = unit(np.zeros((2, 4), np.float32))
    assert np.isfinite(out).all() and not out.any()


def test_a_padded_embedder_has_its_own_name_so_galleries_never_mix(tmp_path):
    path = tmp_path / "emb.onnx"
    digest = tiny_embedding_model(path)
    plain = OnnxEmbedder(path, sha256=digest, size=32)
    padded = OnnxEmbedder(path, sha256=digest, size=32, pad_square=True)
    assert padded.name == plain.name + "-pad" and padded.dim == plain.dim
    crop = np.full((80, 20, 3), 90, np.uint8)
    crop[:, 5:15] = 250  # a tall packet in the middle of a grey background
    assert not np.allclose(plain.embed([crop]), padded.embed([crop]), atol=1e-4)
    from shelfledger.vision.gallery import Gallery

    gallery = Gallery(plain.name, plain.dim)
    with pytest.raises(ValueError):
        Recognizer(padded, gallery)
