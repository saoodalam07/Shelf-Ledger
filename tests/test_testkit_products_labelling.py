"""Labelling from videos by themselves, and the notebook that trains the product detector."""

import json
import uuid
from pathlib import Path

import cv2
import numpy as np
import pytest

from shelfledger.testkit import autolabel, product_notebook, product_training, training
from shelfledger.testkit.common import KitError
from shelfledger.testkit.products import slug
from shelfledger.vision.types import Box, Detection

NIMCO = uuid.UUID("2156454c-e74a-4262-b3b2-d215ac1143df")
CHOCO = uuid.UUID("04fc2f0d-910a-44cb-9c1c-5753d412dc60")
PRODUCTS = {"Nimcos Salty Sticks": NIMCO, "Chocolatto": CHOCO, "Sooper": uuid.uuid4()}


def det(role, x1, y1, x2, y2, score=0.9, named=()):
    return Detection(Box(x1, y1, x2, y2), role, score, named=named)


def grey(w=320, h=180):
    return np.full((h, w, 3), 120, np.uint8)


def with_orange(box=(0.05, 0.3, 0.35, 0.9)):
    img = grey()
    x1, y1, x2, y2 = (int(v * c) for v, c in zip(box, (320, 180, 320, 180), strict=True))
    img[y1:y2, x1:x2] = (0, 110, 255)  # BGR orange
    return img


# ------------------------------------------------------------------------------- the names


def test_a_product_name_becomes_a_short_class_name():
    assert slug("Nimcos Salty Sticks") == "nimcos-salty-sticks"
    assert slug("  Choco-latto!! ") == "choco-latto"


def test_videos_are_found_by_their_names_and_odd_ones_are_reported(tmp_path):
    for n in ("p-nimcos-salty-sticks", "p-basket", "p-mix2", "p-unknown", "notes", "test-fast1"):
        (tmp_path / f"{n}.mp4").write_bytes(b"x")
    jobs, left = autolabel.find_videos(tmp_path, {"nimcos-salty-sticks", "sooper"})
    assert [(j.kind, j.product) for j in jobs] == [
        ("basket", None),
        ("mix", None),
        ("product", "nimcos-salty-sticks"),
    ]
    assert len(left) == 1 and "p-unknown.mp4" in left[0]


def test_a_missing_video_folder_is_refused(tmp_path):
    with pytest.raises(KitError):
        autolabel.find_videos(tmp_path / "nope", set())


# -------------------------------------------------------------------------- one picture


JOB = autolabel.VideoJob(Path("p-sooper.mp4"), "product", "sooper")


def test_a_clear_picture_gets_the_video_product_and_the_people():
    dets = [det("item", 0.5, 0.5, 0.6, 0.8), det("person", 0.4, 0.2, 0.7, 0.9)]
    labels, why = autolabel.label_picture(JOB, dets, grey())
    assert why == "" and [c for c, _ in labels] == ["sooper", "person"]


def test_two_packets_in_a_single_product_video_throw_the_picture_away():
    dets = [det("item", 0.5, 0.5, 0.6, 0.8), det("item", 0.7, 0.5, 0.8, 0.8)]
    labels, why = autolabel.label_picture(JOB, dets, grey())
    assert labels is None and "2 packets" in why


def test_a_weak_or_huge_item_box_is_not_a_packet():
    dets = [det("item", 0.5, 0.5, 0.6, 0.8, score=0.3), det("item", 0.0, 0.0, 0.9, 0.9)]
    labels, why = autolabel.label_picture(JOB, dets, grey())
    assert labels is None and "0 packets" in why


def test_an_item_box_on_the_basket_is_the_basket_not_a_packet():
    img = with_orange()
    dets = [det("item", 0.05, 0.3, 0.35, 0.9), det("item", 0.5, 0.5, 0.6, 0.8)]
    labels, why = autolabel.label_picture(JOB, dets, img)
    assert why == ""
    assert sorted(c for c, _ in labels) == ["sooper", "trolley"]  # the basket is labelled too


def test_the_basket_is_found_by_its_colour_when_the_detector_misses_it():
    box = autolabel.basket_by_colour(with_orange())
    assert box is not None
    assert box.x1 == pytest.approx(0.05, abs=0.03) and box.y2 == pytest.approx(0.9, abs=0.03)
    assert autolabel.basket_by_colour(grey()) is None


def test_the_basket_video_needs_a_basket_and_ignores_packets():
    job = autolabel.VideoJob(Path("p-basket.mp4"), "basket", None)
    labels, why = autolabel.label_picture(job, [det("item", 0.5, 0.5, 0.6, 0.8)], grey())
    assert labels is None and "no basket" in why
    labels, _ = autolabel.label_picture(job, [det("item", 0.5, 0.5, 0.6, 0.8)], with_orange())
    assert [c for c, _ in labels] == ["trolley"]


def test_a_mix_picture_is_used_only_when_every_packet_is_named_with_confidence():
    job = autolabel.VideoJob(Path("p-mix1.mp4"), "mix", None)
    good = [
        det("item", 0.5, 0.5, 0.6, 0.8, named=((NIMCO, 0.95),)),
        det("item", 0.7, 0.5, 0.8, 0.8, named=((CHOCO, 0.9),)),
    ]
    labels, _ = autolabel.label_picture(job, good, grey())
    assert [c for c, _ in labels] == [str(NIMCO), str(CHOCO)]
    unsure = [*good, det("item", 0.1, 0.5, 0.2, 0.8, named=((NIMCO, 0.4),))]
    assert autolabel.label_picture(job, unsure, grey())[0] is None
    assert autolabel.label_picture(job, [det("item", 0.1, 0.5, 0.2, 0.8)], grey())[0] is None


# --------------------------------------------------------------------- a whole dataset


class Scripted:
    """Answers the detections for a picture from the colour of its top-left pixel."""

    def __init__(self, table):
        self.table = table

    def detect(self, image):
        value = int(image[0, 0, 0])  # video compression moves the shade a little
        near = min(self.table, key=lambda k: abs(k - value), default=None)
        return self.table[near] if near is not None and abs(near - value) <= 6 else []


def write_video(path, shades, size=(320, 180), per=3):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, size)
    for shade in shades:
        for _ in range(per):
            img = np.full((size[1], size[0], 3), 128, np.uint8)
            img[:20, :20] = shade
            img[60:120, 100:180] = (shade * 7) % 256  # something that changes between shades
            w.write(img)
    w.release()


def test_videos_become_a_dataset_with_the_last_fifth_kept_for_checking(tmp_path):
    vids = tmp_path / "v"
    vids.mkdir()
    shades = [10, 30, 50, 70, 90, 110, 130, 150, 170, 190]
    write_video(vids / "p-sooper.mp4", shades)
    write_video(vids / "p-chocolatto.mp4", shades)
    one = [det("item", 0.3, 0.3, 0.5, 0.7)]
    table = {s: one for s in shades}
    out = tmp_path / "ds"
    report = autolabel.label_videos(vids, out, PRODUCTS, Scripted(table), every=0.3, min_change=0.0)
    assert report["classes"] == ["chocolatto", "sooper", "trolley", "person"]
    names = training.read_class_names((out / "data.yaml").read_text())
    assert names[-2:] == ["trolley", "person"] and set(names[:-2]) == {"sooper", "chocolatto"}
    train = sorted((out / "train" / "images").iterdir())
    valid = sorted((out / "valid" / "images").iterdir())
    assert train and valid
    last_train = max(int(p.stem.rsplit("-", 1)[1]) for p in train if "sooper" in p.stem)
    first_valid = min(int(p.stem.rsplit("-", 1)[1]) for p in valid if "sooper" in p.stem)
    assert last_train < first_valid  # checking pictures come after the training ones in time
    label = (out / "train" / "labels" / (train[0].stem + ".txt")).read_text().split()
    assert len(label) == 5 and int(label[0]) == names.index(train[0].stem.split("-")[1])
    assert (tmp_path / "ds-check.jpg").is_file() and (out / "report.json").is_file()
    assert report["boxes"]["sooper"] > 0 and report["boxes"]["chocolatto"] > 0
    rep = product_training.check_product_dataset(out)
    assert rep.problems == [] or all("trolley" in p for p in rep.problems)


def test_a_dataset_needs_a_video_of_a_single_product(tmp_path):
    vids = tmp_path / "v"
    vids.mkdir()
    write_video(vids / "p-basket.mp4", [10, 40])
    with pytest.raises(KitError, match="single product"):
        autolabel.label_videos(vids, tmp_path / "ds", PRODUCTS, Scripted({}))


def test_every_picture_thrown_away_is_counted_with_its_reason(tmp_path):
    vids = tmp_path / "v"
    vids.mkdir()
    write_video(vids / "p-sooper.mp4", [10, 40, 70, 100])
    table = {10: [det("item", 0.3, 0.3, 0.5, 0.7)], 40: [], 70: []}
    report = autolabel.label_videos(
        vids, tmp_path / "ds", PRODUCTS, Scripted(table), every=0.3, min_change=0.0
    )
    gone = report["videos"]["p-sooper.mp4"]["thrown_away"]
    assert gone.get("0 packets in view", 0) >= 2


# ----------------------------------------------------------------- training helpers


def test_class_lists_for_a_product_detector_are_checked():
    products, others = product_training.split_names(["a-b", "c", "trolley", "person"])
    assert products == ["a-b", "c"] and others == ["trolley", "person"]
    for bad in (["trolley"], ["a", "person"], ["a", "a", "trolley"], ["A B", "trolley"]):
        with pytest.raises(training.TrainingDataError):
            product_training.split_names(bad)


def test_the_run_options_name_the_products_and_the_basket(tmp_path):
    onnx = tmp_path / "m.onnx"
    onnx.write_bytes(b"model")
    text = product_training.product_run_options(
        onnx, {0: "nimcos-salty-sticks", 1: "chocolatto", 2: "trolley", 3: "person"}, 576
    )
    assert "--classes 2=trolley,3=person" in text
    assert "--product-classes 0=nimcos-salty-sticks,1=chocolatto" in text
    assert "--detector-layout detr --detector-size 576x576" in text
    assert training.sha256_file(onnx) in text
    with pytest.raises(training.TrainingDataError):
        product_training.product_run_options(onnx, {0: "x", 1: "person"}, 576)


def test_columns_of_a_product_detector_can_be_read_off_without_the_role_check():
    names = ["sooper", "chocolatto", "trolley"]
    pairs = [(c, c + 1) for c in range(3) for _ in range(6)]
    assert training.column_map(pairs, names, validate=False) == {
        1: "sooper",
        2: "chocolatto",
        3: "trolley",
    }
    with pytest.raises(training.TrainingDataError):
        training.column_map(pairs, names)  # the old check still refuses product names


def test_the_product_dataset_check_finds_empty_classes_and_leaks(tmp_path):
    for split in ("train", "valid"):
        (tmp_path / split / "images").mkdir(parents=True)
        (tmp_path / split / "labels").mkdir(parents=True)
    (tmp_path / "data.yaml").write_text("names:\n  0: sooper\n  1: trolley\n")
    img = np.full((20, 20, 3), 5, np.uint8)
    for split in ("train", "valid"):  # the same picture in both
        cv2.imwrite(str(tmp_path / split / "images" / "a.jpg"), img)
        (tmp_path / split / "labels" / "a.txt").write_text("0 0.5 0.5 0.2 0.2\n")
    rep = product_training.check_product_dataset(tmp_path)
    assert not rep.ok
    assert any("more than one" in p for p in rep.problems)
    assert any("'trolley'" in p for p in rep.problems)


# ------------------------------------------------------------------------- the notebook


def test_the_product_notebook_cells_compile_and_the_helpers_work_together():
    nb = product_notebook.build_notebook()
    code = [
        "".join(c["source"])
        for c in nb["cells"]
        if c["cell_type"] == "code" and not "".join(c["source"]).startswith("!")
    ]
    for cell in code:
        compile(cell, "cell", "exec")
    helper_cells = [c for c in code if "def check_product_dataset" in c or "def check_dataset" in c]
    assert len(helper_cells) == 2 and all("from shelfledger" not in c for c in helper_cells)
    import sys
    import types

    module = types.ModuleType("colab_helpers")
    sys.modules["colab_helpers"] = module
    try:
        for c in helper_cells:
            exec(compile(c, "helper", "exec"), module.__dict__)  # noqa: S102
    finally:
        del sys.modules["colab_helpers"]
    assert callable(module.check_product_dataset) and callable(module.product_run_options)


def test_the_product_notebook_trains_checks_columns_and_prints_the_options():
    text = product_notebook.notebook_text()
    for needle in (
        "dataset-products.zip",
        "check_product_dataset",
        "column_map(pairs, names, validate=False)",
        "product_run_options(target, columns, SIZE)",
        "detector-products.onnx",
        "RFDETRMedium",
    ):
        assert needle in text
    json.loads(text)


def test_the_product_notebook_in_the_docs_is_the_current_one():
    docs = Path(__file__).resolve().parent.parent / "docs" / "testkit" / "train-products.ipynb"
    assert docs.read_text(encoding="utf-8") == product_notebook.notebook_text(), (
        "Rebuild it: shelfledger-testkit make-product-notebook --out "
        "docs/testkit/train-products.ipynb"
    )
