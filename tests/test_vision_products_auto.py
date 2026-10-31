"""A detector that names the products itself, and a basket that can be anywhere."""

import hashlib
import uuid

import numpy as np
import pytest

from shelfledger.vision.cli import _with_auto_trolleys
from shelfledger.vision.detect import OnnxDetector
from shelfledger.vision.embed import EmbedError
from shelfledger.vision.pipeline import Pipeline, detection_names
from shelfledger.vision.types import Box, Detection
from tests.vision_images import detr_onnx
from tests.vision_scene import (
    IDENTITY,
    SKU_A,
    FakeIds,
    Stage,
    config,
    holder_box,
    item,
    route,
    with_carrier,
)

A, B, C = (uuid.UUID(f"0000000{i}-0000-4000-8000-000000000000") for i in (1, 2, 3))
CLASSES = {0: "item", 1: "item", 2: "item", 3: "trolley", 4: "person"}
PRODUCTS = {0: A, 1: B, 2: C}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def frame():
    return np.full((480, 640, 3), 100, np.uint8)


def product_detector(tmp_path, rows, **kw):
    """rows: (cx, cy, w, h, {column: logit}); every other score is very low."""
    dets = np.array([r[:4] for r in rows], dtype=np.float32)[None]
    logits = np.full((1, len(rows), 5), -20.0, dtype=np.float32)
    for i, r in enumerate(rows):
        for col, value in r[4].items():
            logits[0, i, col] = value
    p = detr_onnx(tmp_path / "d.onnx", dets, logits)
    return OnnxDetector(
        p,
        sha256=sha(p),
        classes=kw.pop("classes", CLASSES),
        layout=kw.pop("layout", "detr"),
        size=(576, 576),
        products=kw.pop("products", PRODUCTS),
        **kw,
    )


def test_an_item_carries_the_name_of_its_product_from_one_picture(tmp_path):
    [d] = product_detector(tmp_path, [(0.5, 0.5, 0.2, 0.3, {1: 4.0, 0: -1.0})]).detect(frame())
    assert d.role == "item"
    (first, p1), (second, p2) = d.named
    assert first == B and second == A and p1 > 0.95 and 0.2 < p2 < 0.3


def test_probabilities_that_are_tiny_are_left_out(tmp_path):
    [d] = product_detector(tmp_path, [(0.5, 0.5, 0.2, 0.3, {2: 3.0})]).detect(frame())
    assert [sku for sku, _ in d.named] == [C]


def test_a_basket_and_a_person_are_found_but_not_named(tmp_path):
    rows = [(0.3, 0.5, 0.3, 0.4, {3: 3.0}), (0.8, 0.5, 0.1, 0.4, {4: 3.0})]
    found = product_detector(tmp_path, rows).detect(frame())
    assert {d.role for d in found} == {"trolley", "person"}
    assert all(d.named == () for d in found)


def test_a_plain_detector_leaves_the_names_empty(tmp_path):
    p = detr_onnx(
        tmp_path / "p.onnx",
        np.array([[[0.5, 0.5, 0.2, 0.3]]], np.float32),
        np.array([[[3.0, -20.0]]], np.float32),
    )
    det = OnnxDetector(
        p, sha256=sha(p), classes={0: "item", 1: "person"}, layout="detr", size=(576, 576)
    )
    [d] = det.detect(frame())
    assert d.named == ()


def test_the_detections_names_become_the_recognizers_answer(tmp_path):
    dets = [Detection(Box(0.1, 0.1, 0.2, 0.2), "item", 0.9, named=((A, 0.9),))]
    assert detection_names(dets, None) == [((A, 0.9),)]


@pytest.mark.parametrize(
    "kw",
    [
        {"layout": "yolo"},
        {"products": {3: A}},  # a trolley column cannot be a product
        {"products": {0: A, 1: A}},  # two classes, one product
    ],
)
def test_product_classes_that_make_no_sense_are_refused(tmp_path, kw):
    with pytest.raises(EmbedError):
        product_detector(tmp_path, [(0.5, 0.5, 0.2, 0.3, {0: 3.0})], **kw)


# ------------------------------------------------------------------------- a basket anywhere


def auto_stage(places=1, **tuning):
    st = Stage()
    cfg = _with_auto_trolleys(config(**tuning), places)
    st.pipeline = Pipeline(
        cfg,
        ids=FakeIds(),
        recognize=lambda dets, image: [d.hint if isinstance(d.hint, tuple) else () for d in dets],
        calibrator=IDENTITY,
        auto_trolley=True,
    )
    return st


def basket(x1, y1, x2, y2, score=0.9):
    return Detection(Box(x1, y1, x2, y2), "trolley", score)


def zone_at(stage, x, y):
    return stage.pipeline._zone_of(Box(x - 0.02, y - 0.02, x + 0.02, y + 0.02))


def test_with_no_basket_in_sight_there_is_no_trolley():
    st = auto_stage()
    st.run(1.0, lambda t: [])
    assert zone_at(st, 0.5, 0.5) is None and zone_at(st, 0.05, 0.05) is None


def test_the_opening_is_wherever_the_basket_is_seen():
    st = auto_stage()
    st.run(1.0, lambda t: [basket(0.05, 0.50, 0.35, 0.95)])
    assert zone_at(st, 0.20, 0.70) == ("trolley", 0)
    assert zone_at(st, 0.80, 0.70) is None


def test_the_opening_follows_the_basket_when_it_is_moved():
    st = auto_stage()
    st.run(1.0, lambda t: [basket(0.05, 0.50, 0.35, 0.95)])
    st.run(2.0, lambda t: [basket(0.60, 0.45, 0.90, 0.90)])
    assert zone_at(st, 0.75, 0.65) == ("trolley", 0)
    assert zone_at(st, 0.20, 0.70) is None


def test_a_hidden_basket_keeps_its_place_longer_then_is_forgotten_and_can_be_found_again():
    st = auto_stage()
    st.run(1.0, lambda t: [basket(0.05, 0.50, 0.35, 0.95)])
    st.run(8.0, lambda t: [])  # a hand over it, even for long
    assert zone_at(st, 0.20, 0.70) == ("trolley", 0)
    st.run(5.0, lambda t: [])  # gone for good
    assert zone_at(st, 0.20, 0.70) is None
    st.run(1.0, lambda t: [basket(0.60, 0.10, 0.90, 0.40)])  # a basket far from the old place
    assert zone_at(st, 0.75, 0.25) == ("trolley", 0)


def test_two_baskets_get_two_trolleys():
    st = auto_stage(places=2)
    st.run(1.0, lambda t: [basket(0.05, 0.50, 0.30, 0.95), basket(0.60, 0.50, 0.90, 0.95)])
    zones = {zone_at(st, 0.17, 0.70), zone_at(st, 0.75, 0.70)}
    assert zones == {("trolley", 0), ("trolley", 1)}


def test_a_packet_put_into_a_basket_far_from_any_drawn_opening_is_billed():
    st = auto_stage()
    box = basket(0.05, 0.55, 0.40, 0.98)
    dest = (0.22, 0.78)
    st.run(3.0, lambda t: [box, item(0.55, 0.45, SKU_A)])
    leg = route((1.0, 3.0, (0.55, 0.45), dest))

    def scene(t):
        return [box, *with_carrier(t, leg(t), 1.0, 3.4, SKU_A)]

    st.run(5.0, scene)
    [add] = st.of("cart_add")
    assert add["trolley_no"] == 1 and add["sku_id"] == str(SKU_A)


def test_the_auto_places_replace_the_drawn_trolleys_and_the_racks():
    cfg = _with_auto_trolleys(config(), 3)
    assert [t.trolley_no for t in cfg.trolleys] == [1, 2, 3]
    assert cfg.lanes == []
    assert holder_box(0.5, 0.5) is not None and item(0.1, 0.1) is not None


# --------------------------------------------------------------------------- the command line


def _args(tmp_path, products_json, **over):
    import argparse

    from shelfledger.vision.cli import build_parser

    onnx = detr_onnx(
        tmp_path / "d.onnx",
        np.array([[[0.5, 0.5, 0.2, 0.3]]], np.float32),
        np.array([[[3.0, -20.0, -20.0, -20.0, -20.0]]], np.float32),
    )
    argv = [
        "run", "--config", "c.json", "--source", "x.mp4", "--detector", str(onnx),
        "--detector-sha256", sha(onnx), "--detector-layout", "detr", "--detector-size", "576x576",
    ]  # fmt: skip
    for k, v in over.items():
        argv += [f"--{k.replace('_', '-')}", v]
    ns = build_parser().parse_args(argv)
    assert isinstance(ns, argparse.Namespace)
    return ns


def _products_file(tmp_path):
    import json

    p = tmp_path / "products.json"
    rows = [
        {"name": "Nimcos Salty Sticks", "sku_id": str(A)},
        {"name": "Chocolatto", "sku_id": str(B)},
        {"name": "Sooper", "sku_id": str(C)},
    ]
    p.write_text(json.dumps({"version": 1, "products": rows}))
    return str(p)


def test_product_classes_are_matched_to_products_by_their_short_names(tmp_path):
    from shelfledger.vision.cli import _detector

    ns = _args(
        tmp_path,
        None,
        product_classes="0=nimcos-salty-sticks,1=chocolatto,2=sooper",
        classes="3=trolley,4=person",
        products=_products_file(tmp_path),
    )
    det = _detector(ns)
    assert det._products == {0: A, 1: B, 2: C}
    assert det._classes[3] == "trolley" and det._classes[0] == "item"


def test_product_classes_need_the_products_file_and_known_names(tmp_path):
    from shelfledger.vision.cli import _detector

    with pytest.raises(EmbedError, match="products.json"):
        _detector(_args(tmp_path, None, product_classes="0=sooper"))
    with pytest.raises(EmbedError, match="every name"):
        _detector(
            _args(tmp_path, None, product_classes="0=biscuit", products=_products_file(tmp_path))
        )
    with pytest.raises(EmbedError, match="twice"):
        _detector(
            _args(
                tmp_path,
                None,
                product_classes="0=sooper",
                classes="0=person",
                products=_products_file(tmp_path),
            )
        )


def test_without_product_classes_the_old_default_classes_still_apply(tmp_path):
    from shelfledger.vision.cli import _detector

    det = _detector(_args(tmp_path, None))
    assert det._classes == {0: "person", 1: "item"} and det._products == {}


def test_a_whole_run_with_a_product_detector_and_a_basket_anywhere(tmp_path, capsys):
    import cv2

    from shelfledger.vision.cli import main

    rows = [(0.3, 0.6, 0.2, 0.3, {3: 3.0}), (0.3, 0.6, 0.08, 0.12, {1: 4.0})]
    dets = np.array([r[:4] for r in rows], dtype=np.float32)[None]
    logits = np.full((1, 2, 5), -20.0, dtype=np.float32)
    for i, r in enumerate(rows):
        for col, value in r[4].items():
            logits[0, i, col] = value
    onnx = detr_onnx(tmp_path / "d.onnx", dets, logits)
    video = tmp_path / "v.avi"
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (320, 240))
    for _ in range(30):
        w.write(np.full((240, 320, 3), 90, np.uint8))
    w.release()
    cfg = tmp_path / "cam.json"
    cfg.write_text(config().model_dump_json())
    out = tmp_path / "events.jsonl"
    code = main(
        [
            "run", "--config", str(cfg), "--source", str(video), "--detector", str(onnx),
            "--detector-sha256", sha(onnx), "--detector-layout", "detr",
            "--detector-size", "576x576", "--classes", "3=trolley,4=person",
            "--product-classes", "0=nimcos-salty-sticks,1=chocolatto,2=sooper",
            "--products", _products_file(tmp_path), "--auto-trolley", "1",
            "--dry-run", "--out", str(out),
        ]
    )  # fmt: skip
    assert code == 0
    assert "frames" in capsys.readouterr().out
