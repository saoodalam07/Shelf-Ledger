"""Turning Roboflow outlines into tight boxes, split by video."""

from __future__ import annotations

import pytest

from shelfledger.testkit import seg_training as st

NAMES = ["chocolatto", "nimcos-salty-sticks", "person", "sooper", "trolley"]


def test_a_polygon_becomes_the_box_that_just_touches_it():
    cls, box = st.parse_label_line("3 0.2 0.3 0.4 0.3 0.4 0.7 0.2 0.7")
    assert cls == 3 and box == pytest.approx((0.2, 0.3, 0.4, 0.7))


def test_a_triangle_is_boxed_by_its_extreme_points():
    _, box = st.parse_label_line("0 0.5 0.1 0.9 0.8 0.1 0.8")
    assert box == pytest.approx((0.1, 0.1, 0.9, 0.8))


def test_a_box_line_is_understood_too():
    _, box = st.parse_label_line("1 0.5 0.5 0.2 0.4")
    assert box == pytest.approx((0.4, 0.3, 0.6, 0.7))


@pytest.mark.parametrize(
    "line",
    [
        "",
        "x 0.1 0.2 0.3 0.4",
        "0 0.1 0.2",
        "0 0.1 0.2 0.3 0.4 0.5",
        "0 nan 0.1 0.2 0.3",
        "-1 0.5 0.5 0.1 0.1",
    ],
)
def test_lines_that_make_no_sense_are_refused(line):
    assert st.parse_label_line(line) is None


def test_points_outside_the_picture_are_cut_to_it():
    _, box = st.parse_label_line("0 -0.2 0.1 1.3 0.1 1.3 0.9 -0.2 0.9")
    assert box == pytest.approx((0.0, 0.1, 1.0, 0.9))


def test_only_the_biggest_trolley_piece_is_kept():
    items = [
        ("trolley", (0.0, 0.0, 0.6, 0.6)),
        ("trolley", (0.1, 0.1, 0.2, 0.2)),
        ("trolley", (0.3, 0.3, 0.4, 0.4)),
        ("sooper", (0.7, 0.2, 0.8, 0.6)),
    ]
    dropped: dict = {}
    kept = st.clean_boxes(items, dropped=dropped)
    assert [n for n, _ in kept].count("trolley") == 1
    assert ("trolley", (0.0, 0.0, 0.6, 0.6)) in kept and dropped["extra_trolley_piece"] == 2


def test_specks_and_copies_are_dropped_but_two_packets_side_by_side_are_not():
    items = [
        ("sooper", (0.1, 0.1, 0.2, 0.4)),
        ("sooper", (0.101, 0.101, 0.2, 0.4)),  # the same packet twice
        ("sooper", (0.5, 0.5, 0.505, 0.505)),  # a speck
        ("sooper", (0.3, 0.1, 0.4, 0.4)),  # a second, separate packet
    ]
    dropped: dict = {}
    kept = st.clean_boxes(items, dropped=dropped)
    assert len(kept) == 2 and dropped == {"too_small": 1, "duplicate": 1}


def test_the_video_is_found_from_roboflows_picture_name():
    assert st.video_of("tr-multi9_mp4-0004_jpg.rf.abc123.jpg") == "tr-multi9"
    assert st.video_of("test-multi1_mp4-0015_jpg.rf.zz.jpg") == "test-multi1"
    assert st.video_of("plain.jpg") == "plain"


def test_the_split_keeps_a_video_whole_and_is_repeatable():
    videos = [f"v{i}" for i in range(20)] * 5  # many pictures per video
    train, valid = st.split_videos(videos, 0.15, seed=1)
    assert not set(train) & set(valid) and len(train) + len(valid) == 20
    assert 2 <= len(valid) <= 4
    assert (train, valid) == st.split_videos(videos, 0.15, seed=1)


def test_too_few_videos_cannot_be_split_honestly():
    with pytest.raises(ValueError, match="at least 4"):
        st.split_videos(["a", "b", "c"])


def _export(tmp_path, videos=8, per_video=3):
    root = tmp_path / "export"
    for split in ("train",):
        (root / split / "images").mkdir(parents=True)
        (root / split / "labels").mkdir(parents=True)
    for v in range(videos):
        for k in range(per_video):
            stem = f"vid{v}_mp4-{k:04d}_jpg.rf.h{v}{k}"
            (root / "train" / "images" / (stem + ".jpg")).write_bytes(b"x")
            lines = [
                "4 0.0 0.0 0.5 0.0 0.5 0.5 0.0 0.5",  # trolley
                "4 0.1 0.1 0.15 0.1 0.15 0.15 0.1 0.15",  # a trolley piece
                f"{[0, 1, 3][v % 3]} 0.6 0.2 0.7 0.2 0.7 0.6 0.6 0.6",  # a packet
                "2 0.8 0.8 0.95 0.8 0.95 0.95 0.8 0.95",  # person
            ]
            (root / "train" / "labels" / (stem + ".txt")).write_text("\n".join(lines) + "\n")
    return root


def test_the_dataset_is_built_split_by_video_with_five_classes(tmp_path):
    root = _export(tmp_path)
    report = st.build_detection_dataset(root, tmp_path / "out", NAMES, seed=0)
    train_v, valid_v = report["videos"]["train"], report["videos"]["valid"]
    assert not set(train_v) & set(valid_v)
    assert report["split"]["train"]["pictures"] + report["split"]["valid"]["pictures"] == 24
    assert report["dropped"]["extra_trolley_piece"] == 24
    # a picture is in train or valid, and its label has one trolley, a product and a person
    for split in ("train", "valid"):
        for label in (tmp_path / "out" / split / "labels").glob("*.txt"):
            classes = [int(line.split()[0]) for line in label.read_text().splitlines()]
            assert classes.count(4) == 1 and classes.count(2) == 1 and len(classes) == 3
    assert (tmp_path / "out" / "train" / "images").is_dir()


def test_warnings_say_which_class_has_too_few_boxes(tmp_path):
    report = st.build_detection_dataset(_export(tmp_path), tmp_path / "out", NAMES)
    assert any("nimcos" in w or "chocolatto" in w or "sooper" in w for w in report["warnings"])


def test_data_yaml_lists_every_class_in_order(tmp_path):
    (tmp_path / "d").mkdir()
    text = st.write_data_yaml(tmp_path / "d", NAMES).read_text()
    assert "nc: 5" in text and "  0: chocolatto" in text and "  4: trolley" in text


def test_both_kinds_of_run_options_are_written(tmp_path):
    onnx = tmp_path / "detector.onnx"
    onnx.write_bytes(b"model")
    item = st.item_options(onnx, NAMES, 640, "xyxy")
    named = st.name_options(onnx, NAMES, 640, "xyxy")
    assert "--classes 0=item,1=item,2=person,3=item,4=trolley" in item
    assert "--product-classes" not in item
    assert "--classes 2=person,4=trolley" in named
    assert "--product-classes 0=chocolatto,1=nimcos-salty-sticks,3=sooper" in named
    assert "--detector-sha256" in item and "--detector-size 640x640" in item
    with pytest.raises(ValueError):
        st.item_options(onnx, NAMES, 640, "bad")


# ---------------------------------------------------------------------------- the notebook


def test_the_seg_notebook_in_the_docs_is_the_current_one():
    from pathlib import Path

    from shelfledger.testkit import seg_notebook

    shipped = Path(__file__).resolve().parents[1] / "docs" / "testkit" / "train-yolo26-seg.ipynb"
    assert shipped.read_text(encoding="utf-8") == seg_notebook.notebook_text(), (
        "Rebuild it: shelfledger-testkit make-seg-notebook "
        "--out docs/testkit/train-yolo26-seg.ipynb"
    )


def test_the_seg_notebook_cells_run_as_python_and_its_helpers_work_together(tmp_path):
    from shelfledger.testkit import seg_notebook

    cells = [c for c in seg_notebook.build_notebook()["cells"] if c["cell_type"] == "code"]
    sources = ["".join(c["source"]) for c in cells]
    for source in sources:
        if not source.startswith("!"):
            compile(source, "cell", "exec")
    base, yolo, seg = seg_notebook._modules()
    namespace: dict = {}
    for code in (base, yolo, seg):
        exec(compile(code, "helpers", "exec"), namespace)  # noqa: S102
    # the notebook sets CLASSES from the dataset, and the helpers it calls must use it
    namespace["CLASSES"] = tuple(NAMES)
    export = _export(tmp_path)
    report = namespace["build_detection_dataset"](export, tmp_path / "out", NAMES)
    assert report["split"]["train"]["pictures"] > 0
    for name in (
        "build_detection_dataset",
        "write_data_yaml",
        "item_options",
        "name_options",
        "check_export",
        "output_layout",
        "read_class_names",
    ):
        assert name in namespace and name in "\n".join(sources), name
