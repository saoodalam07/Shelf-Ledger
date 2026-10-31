"""The ONNX detector (on tiny stand-in models with known answers) and the picture sources."""

import hashlib
import time
from datetime import UTC, datetime, timedelta

import cv2
import numpy as np
import pytest

from shelfledger.vision.detect import MAX_IMAGE_PIXELS, OnnxDetector, check_image, nms
from shelfledger.vision.embed import EmbedError
from shelfledger.vision.sources import (
    CaptureSource,
    ListSource,
    SourceError,
    SourceSpec,
    redact_url,
    synthetic_frame,
)
from shelfledger.vision.types import TimedFrame
from tests.vision_images import constant_onnx, detr_onnx

START = datetime(2026, 5, 1, 12, 0, tzinfo=UTC)
CLASSES = {0: "person", 1: "item"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def yolo(rows, *, transposed=False):
    """rows: (cx, cy, w, h, score_person, score_item) in model pixels."""
    arr = np.array(rows, dtype=np.float32)
    return arr[None] if transposed else arr.T[None]


def make(tmp_path, output, *, layout="yolo", **kw):
    p = constant_onnx(tmp_path / "m.onnx", output)
    return OnnxDetector(p, sha256=sha(p), classes=CLASSES, layout=layout, **kw)


def frame(w=640, h=640):
    return np.zeros((h, w, 3), np.uint8)


# ============================================================================== RF-DETR answers

DETR_COLUMNS = {1: "person", 2: "item", 3: "trolley"}


def detr(tmp_path, rows, *, columns=4, names=("dets", "labels"), classes=None, **kw):
    """rows: (cx, cy, w, h, column, logit) -- one query each; every other score is very low."""
    dets = np.array([r[:4] for r in rows], dtype=np.float32)[None]
    logits = np.full((1, len(rows), columns), -20.0, dtype=np.float32)
    for i, r in enumerate(rows):
        logits[0, i, int(r[4])] = r[5]
    p = detr_onnx(tmp_path / "d.onnx", dets, logits, names=names)
    return OnnxDetector(
        p,
        sha256=sha(p),
        classes=classes or DETR_COLUMNS,
        layout="detr",
        size=(576, 576),
        **kw,
    )


def test_detr_boxes_are_already_normalised_and_scores_go_through_a_sigmoid(tmp_path):
    [d] = detr(tmp_path, [(0.5, 0.5, 0.2, 0.4, 2, 3.0)]).detect(frame())
    assert d.role == "item"
    assert (d.box.x1, d.box.y1, d.box.x2, d.box.y2) == pytest.approx((0.4, 0.3, 0.6, 0.7), abs=1e-5)
    assert d.score == pytest.approx(1 / (1 + np.exp(-3.0)), abs=1e-5)


def test_detr_squashes_so_a_wide_picture_needs_no_padding_correction(tmp_path):
    [d] = detr(tmp_path, [(0.25, 0.5, 0.1, 0.2, 1, 4.0)]).detect(frame(1280, 640))
    assert (d.box.x1, d.box.x2) == pytest.approx((0.2, 0.3), abs=1e-5)
    assert (d.box.y1, d.box.y2) == pytest.approx((0.4, 0.6), abs=1e-5)


def test_detr_columns_pick_the_role(tmp_path):
    found = detr(
        tmp_path,
        [(0.2, 0.2, 0.1, 0.1, 1, 5.0), (0.5, 0.5, 0.1, 0.1, 2, 5.0), (0.8, 0.8, 0.1, 0.1, 3, 5.0)],
    ).detect(frame())
    assert sorted(d.role for d in found) == ["item", "person", "trolley"]


def test_detr_ignores_the_spare_column_and_weak_scores(tmp_path):
    rows = [(0.3, 0.3, 0.1, 0.1, 0, 9.0), (0.7, 0.7, 0.1, 0.1, 2, -2.0)]  # sigmoid(-2) = 0.12
    assert detr(tmp_path, rows).detect(frame()) == []


def test_detr_score_limit_can_be_raised(tmp_path):
    rows = [(0.5, 0.5, 0.1, 0.1, 2, 1.0)]  # sigmoid(1) = 0.73
    assert len(detr(tmp_path, rows).detect(frame())) == 1
    assert detr(tmp_path, rows, score_min=0.9).detect(frame()) == []


def test_detr_takes_the_better_of_the_wanted_columns(tmp_path):
    dets = np.array([[[0.5, 0.5, 0.2, 0.2]]], dtype=np.float32)
    logits = np.array([[[-20.0, 1.0, 3.0, -5.0]]], dtype=np.float32)
    p = detr_onnx(tmp_path / "d.onnx", dets, logits)
    det = OnnxDetector(p, sha256=sha(p), classes=DETR_COLUMNS, layout="detr", size=(576, 576))
    [d] = det.detect(frame())
    assert d.role == "item"


def test_detr_without_the_usual_output_names_uses_the_order(tmp_path):
    [d] = detr(tmp_path, [(0.5, 0.5, 0.2, 0.2, 3, 5.0)], names=("a", "b")).detect(frame())
    assert d.role == "trolley"


def test_detr_duplicates_of_one_role_are_merged(tmp_path):
    rows = [(0.5, 0.5, 0.2, 0.2, 2, 5.0), (0.505, 0.5, 0.2, 0.2, 2, 4.0)]
    assert len(detr(tmp_path, rows).detect(frame())) == 1


def test_detr_normalises_with_the_imagenet_mean_and_spread(tmp_path):
    det = detr(tmp_path, [(0.5, 0.5, 0.2, 0.2, 2, 5.0)])
    blank = np.zeros((300, 400, 3), np.uint8)
    tensor, scale, pad_x, pad_y = det._prepare(blank)
    assert tensor.shape == (1, 3, 576, 576) and (scale, pad_x, pad_y) == (1.0, 0.0, 0.0)
    expected_rgb = -np.array([0.485, 0.456, 0.406]) / np.array([0.229, 0.224, 0.225])
    assert tensor[0, :, 0, 0] == pytest.approx(expected_rgb, abs=1e-5)


def test_detr_normalisation_keeps_red_and_blue_the_right_way_round(tmp_path):
    det = detr(tmp_path, [(0.5, 0.5, 0.2, 0.2, 2, 5.0)])
    red_in_bgr = np.zeros((64, 64, 3), np.uint8)
    red_in_bgr[:, :, 2] = 255
    tensor, *_ = det._prepare(red_in_bgr)
    assert tensor[0, 0, 0, 0] == pytest.approx((1.0 - 0.485) / 0.229, abs=1e-4)  # channel 0 = red


def test_detr_needs_the_classes_to_fit_the_answer(tmp_path):
    with pytest.raises(EmbedError):
        detr(tmp_path, [(0.5, 0.5, 0.2, 0.2, 1, 5.0)], columns=3).detect(frame())


def test_detr_odd_shapes_are_refused(tmp_path):
    dets = np.zeros((1, 5, 3), np.float32)  # not four numbers per box
    logits = np.zeros((1, 5, 4), np.float32)
    p = detr_onnx(tmp_path / "d.onnx", dets, logits)
    det = OnnxDetector(p, sha256=sha(p), classes=DETR_COLUMNS, layout="detr", size=(576, 576))
    with pytest.raises(EmbedError):
        det.detect(frame())


def test_detr_a_non_number_is_refused(tmp_path):
    dets = np.array([[[0.5, 0.5, np.nan, 0.2]]], np.float32)
    logits = np.full((1, 1, 4), 5.0, np.float32)
    p = detr_onnx(tmp_path / "d.onnx", dets, logits)
    det = OnnxDetector(p, sha256=sha(p), classes=DETR_COLUMNS, layout="detr", size=(576, 576))
    with pytest.raises(EmbedError):
        det.detect(frame())


# ===================================================================== reading the answer


@pytest.mark.parametrize("transposed", [False, True])
def test_a_square_picture_gives_normalised_boxes(tmp_path, transposed):
    det = make(tmp_path, yolo([(320, 320, 64, 128, 0.9, 0.0)], transposed=transposed))
    [d] = det.detect(frame())
    assert d.role == "person" and d.score == pytest.approx(0.9)
    b = d.box
    assert (b.x1, b.y1, b.x2, b.y2) == pytest.approx((0.45, 0.4, 0.55, 0.6))


def test_a_wide_picture_is_mapped_back_through_the_padding(tmp_path):
    # 1280x720 -> scale 0.5, picture 640x360 padded by 140 top and bottom.
    # model box x 100..300, y 140..500  ->  original x 200..600, y 0..720
    det = make(tmp_path, yolo([(200, 320, 200, 360, 0.0, 0.8)]))
    [d] = det.detect(frame(1280, 720))
    assert d.role == "item"
    assert (d.box.x1, d.box.y1, d.box.x2, d.box.y2) == pytest.approx(
        (200 / 1280, 0.0, 600 / 1280, 1.0), abs=2e-3
    )


def test_a_tall_picture_is_mapped_back_through_the_padding(tmp_path):
    # 360x720 -> scale 0.888..., picture 320x640 padded 160 left and right
    det = make(tmp_path, yolo([(320, 320, 160, 320, 0.7, 0.0)]))
    [d] = det.detect(frame(360, 720))
    # centre of the model is the centre of the picture
    assert d.box.center == pytest.approx((0.5, 0.5), abs=2e-3)
    assert d.box.w == pytest.approx(160 / 320, abs=2e-3)
    assert d.box.h == pytest.approx(320 / 640, abs=2e-3)


def test_boxes_hanging_over_the_edge_are_clipped(tmp_path):
    det = make(tmp_path, yolo([(10, 10, 100, 100, 0.9, 0.0)]))
    [d] = det.detect(frame())
    assert d.box.x1 == 0.0 and d.box.y1 == 0.0 and 0.0 < d.box.x2 < 1.0


def test_boxes_with_no_size_are_dropped(tmp_path):
    rows = [
        (320, 320, 0.01, 50, 0.9, 0),  # a hair-thin sliver
        (-300, 320, 100, 100, 0.9, 0),  # entirely off the left edge: clips to nothing
        (320, 320, 64, 64, 0.9, 0),  # the only real one
    ]
    out = make(tmp_path, yolo(rows)).detect(frame())
    assert len(out) == 1 and out[0].box.w == pytest.approx(0.1, abs=1e-3)


def test_weak_scores_are_dropped(tmp_path):
    det = make(tmp_path, yolo([(320, 320, 64, 64, 0.2, 0.1)]), score_min=0.25)
    assert det.detect(frame()) == []


def test_the_threshold_can_be_raised(tmp_path):
    rows = [(100, 100, 50, 50, 0.9, 0), (500, 500, 50, 50, 0.4, 0)]
    assert len(make(tmp_path, yolo(rows), score_min=0.3).detect(frame())) == 2
    assert len(make(tmp_path, yolo(rows), score_min=0.5).detect(frame())) == 1


def test_overlapping_duplicates_are_merged_per_role(tmp_path):
    rows = [(300, 300, 100, 100, 0.9, 0), (305, 300, 100, 100, 0.7, 0), (500, 500, 40, 40, 0, 0.8)]
    out = make(tmp_path, yolo(rows)).detect(frame())
    assert sorted(d.role for d in out) == ["item", "person"]
    assert next(d for d in out if d.role == "person").score == pytest.approx(0.9)


def test_a_person_and_an_item_in_the_same_place_are_both_kept(tmp_path):
    rows = [(300, 300, 100, 100, 0.9, 0), (300, 300, 100, 100, 0, 0.8)]
    assert len(make(tmp_path, yolo(rows)).detect(frame())) == 2


def test_the_best_detections_come_first(tmp_path):
    rows = [(100, 100, 40, 40, 0.5, 0), (400, 400, 40, 40, 0.9, 0), (250, 250, 40, 40, 0, 0.7)]
    scores = [d.score for d in make(tmp_path, yolo(rows)).detect(frame())]
    assert scores == sorted(scores, reverse=True)


def test_classes_nobody_asked_for_are_ignored(tmp_path):
    rows = [(300, 300, 100, 100, 0.0, 0.0, 0.9)]  # class 2: not in CLASSES
    p = constant_onnx(tmp_path / "m.onnx", yolo(rows))
    det = OnnxDetector(p, sha256=sha(p), classes=CLASSES, num_classes=3)
    assert det.detect(frame()) == []


def test_a_trolley_class_is_found_as_its_own_role(tmp_path):
    rows = [(320, 320, 200, 200, 0.0, 0.0, 0.9), (100, 100, 40, 40, 0.0, 0.8, 0.0)]
    p = constant_onnx(tmp_path / "m.onnx", yolo(rows))
    classes = {0: "person", 1: "item", 2: "trolley"}
    det = OnnxDetector(p, sha256=sha(p), classes=classes, num_classes=3)
    found = {d.role: d for d in det.detect(frame())}
    assert set(found) == {"item", "trolley"}
    assert (found["trolley"].box.x1, found["trolley"].box.x2) == pytest.approx((0.34375, 0.65625))


def test_two_trolleys_one_inside_the_other_are_not_merged_like_items(tmp_path):
    # items inside a bigger item box are dropped; a trolley box is never dropped for that reason
    rows = [(320, 320, 400, 400, 0.0, 0.0, 0.9), (320, 320, 100, 100, 0.0, 0.0, 0.8)]
    p = constant_onnx(tmp_path / "m.onnx", yolo(rows))
    det = OnnxDetector(p, sha256=sha(p), classes={0: "person", 1: "item", 2: "trolley"})
    assert [d.role for d in det.detect(frame())] == ["trolley", "trolley"]


def test_xyxy_layout(tmp_path):
    out = np.array([[[64, 128, 192, 384, 0.9, 0], [320, 320, 384, 384, 0.1, 1]]], np.float32)
    [d] = make(tmp_path, out, layout="xyxy").detect(frame())
    assert (d.box.x1, d.box.y1, d.box.x2, d.box.y2) == pytest.approx((0.1, 0.2, 0.3, 0.6))
    assert d.role == "person"


def test_nothing_found_is_an_empty_list(tmp_path):
    assert make(tmp_path, np.zeros((1, 6, 10), np.float32)).detect(frame()) == []


def test_a_flood_of_boxes_is_capped(tmp_path):
    n = 2000
    xs = np.linspace(20, 620, n)
    rows = [(x, 20 + (i % 40) * 14, 4, 4, 0.9, 0) for i, x in enumerate(xs)]
    assert len(make(tmp_path, yolo(rows), nms_iou=0.99).detect(frame())) <= 300


# ===================================================================== refusing bad input


def test_a_model_that_is_not_the_pinned_one_is_refused(tmp_path):
    p = constant_onnx(tmp_path / "m.onnx", yolo([(1, 1, 1, 1, 0.9, 0)]))
    with pytest.raises(EmbedError, match="SHA-256"):
        OnnxDetector(p, sha256="0" * 64, classes=CLASSES)


def test_the_pin_is_case_insensitive(tmp_path):
    p = constant_onnx(tmp_path / "m.onnx", yolo([(1, 1, 1, 1, 0.9, 0)]))
    OnnxDetector(p, sha256=sha(p).upper(), classes=CLASSES)


@pytest.mark.parametrize(
    "kw",
    [
        {"classes": {}},
        {"classes": {0: "cat"}},
        {"score_min": 0.0},
        {"score_min": 1.0},
        {"nms_iou": 0.0},
        {"size": (8, 640)},
        {"size": (640, 5000)},
    ],
)
def test_bad_settings_are_refused(tmp_path, kw):
    p = constant_onnx(tmp_path / "m.onnx", yolo([(1, 1, 1, 1, 0.9, 0)]))
    base = {"sha256": sha(p), "classes": CLASSES}
    with pytest.raises(EmbedError):
        OnnxDetector(p, **{**base, **kw})


@pytest.mark.parametrize(
    ("layout", "shape"),
    [("yolo", (1, 9, 5)), ("yolo", (2, 6, 5)), ("yolo", (6, 5)), ("xyxy", (1, 4, 5))],
)
def test_an_unexpected_output_shape_is_refused(tmp_path, layout, shape):
    det = make(tmp_path, np.full(shape, 0.9, np.float32), layout=layout)
    with pytest.raises(EmbedError, match="shape"):
        det.detect(frame())


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_a_non_number_in_the_answer_is_refused(tmp_path, bad):
    arr = yolo([(300, 300, 100, 100, 0.9, 0)])
    arr[0, 0, 0] = bad
    with pytest.raises(EmbedError, match="non-number"):
        make(tmp_path, arr).detect(frame())


@pytest.mark.parametrize(
    "image",
    [
        None,
        "picture",
        np.zeros((100, 100), np.uint8),
        np.zeros((100, 100, 4), np.uint8),
        np.zeros((100, 100, 3), np.float32),
        np.zeros((8, 100, 3), np.uint8),
        np.zeros((100, 8, 3), np.uint8),
    ],
)
def test_bad_pictures_are_refused(image):
    with pytest.raises(EmbedError):
        check_image(image)


def test_an_absurdly_large_picture_is_refused():
    huge = np.lib.stride_tricks.as_strided(
        np.zeros(1, np.uint8), shape=(10_000, MAX_IMAGE_PIXELS // 10_000 + 10, 3), strides=(0, 0, 0)
    )
    with pytest.raises(EmbedError):
        check_image(huge)


# ===================================================================== NMS


def test_nms_keeps_the_best_and_drops_overlaps():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], np.float32)
    assert nms(boxes, np.array([0.5, 0.9, 0.6], np.float32), 0.5) == [1, 2]


def test_nms_keeps_touching_boxes():
    boxes = np.array([[0, 0, 10, 10], [10, 0, 20, 10]], np.float32)
    assert nms(boxes, np.array([0.9, 0.8], np.float32), 0.5) == [0, 1]


def test_nms_on_nothing_and_on_one():
    assert nms(np.zeros((0, 4), np.float32), np.zeros(0, np.float32), 0.5) == []
    assert nms(np.array([[0, 0, 1, 1]], np.float32), np.array([0.3], np.float32), 0.5) == [0]


def test_nms_with_a_zero_size_box_does_not_divide_by_zero():
    boxes = np.array([[5, 5, 5, 5], [5, 5, 5, 5]], np.float32)
    assert len(nms(boxes, np.array([0.9, 0.8], np.float32), 0.5)) >= 1


# ===================================================================== addresses


def test_a_password_in_an_address_is_hidden():
    out = redact_url("rtsp://admin:s3cret@10.0.0.5:554/stream1?x=1")
    assert "s3cret" not in out and "admin" not in out
    assert out == "rtsp://***@10.0.0.5:554/stream1?x=1"


def test_an_address_without_a_password_is_unchanged():
    assert redact_url("rtsp://10.0.0.5/s") == "rtsp://10.0.0.5/s"


def test_only_a_user_name_is_hidden_too():
    assert "bob" not in redact_url("rtsp://bob@10.0.0.5/s")


def test_a_broken_address_is_not_echoed():
    assert redact_url("http://[bad") == "<unreadable address>"


def test_the_label_never_shows_the_password():
    spec = SourceSpec.parse("rtsps://u:pw@cam.local/x")
    assert "pw" not in spec.label() and spec.kind == "stream"


@pytest.mark.parametrize("n", ["0", "5", "9"])
def test_camera_numbers(n):
    assert SourceSpec.parse(f"camera:{n}") == SourceSpec("camera", int(n))


@pytest.mark.parametrize(
    "text", ["camera:10", "camera:-1", "camera:", "camera:x", "ftp://host/x", "file:///etc/passwd"]
)
def test_unsafe_sources_are_refused(text):
    with pytest.raises(SourceError):
        SourceSpec.parse(text)


def test_a_missing_file_is_refused():
    with pytest.raises(SourceError, match="does not exist"):
        SourceSpec.parse("/definitely/not/here.mp4")


def test_an_existing_file_is_accepted(tmp_path):
    p = tmp_path / "v.avi"
    p.write_bytes(b"x")
    assert SourceSpec.parse(str(p)) == SourceSpec("file", str(p))


# ===================================================================== video files


def write_video(path, n=30, fps=10, size=(64, 48)):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    assert w.isOpened()
    for i in range(n):
        img = np.full((size[1], size[0], 3), (i * 8) % 256, np.uint8)
        w.write(img)
    w.release()
    return path


def test_a_file_is_replayed_with_times_from_its_start(tmp_path):
    p = write_video(tmp_path / "v.avi", n=20, fps=10)
    src = CaptureSource(SourceSpec.parse(str(p)), start=START)
    frames = list(src)
    src.close()
    assert len(frames) == 20
    secs = [(f.ts - START).total_seconds() for f in frames]
    assert secs == sorted(secs) and secs[0] == pytest.approx(0.0, abs=0.11)
    assert secs[-1] == pytest.approx(1.9, abs=0.15)
    assert all(f.image.shape == (48, 64, 3) for f in frames)


def test_max_fps_thins_the_frames(tmp_path):
    p = write_video(tmp_path / "v.avi", n=40, fps=20)
    src = CaptureSource(SourceSpec.parse(str(p)), start=START, max_fps=5)
    frames = list(src)
    src.close()
    assert 9 <= len(frames) <= 11  # 2 seconds at 5 per second
    gaps = np.diff([(f.ts - START).total_seconds() for f in frames])
    assert (gaps >= 0.19).all()


def test_a_file_that_is_not_a_video_is_refused_politely(tmp_path):
    p = tmp_path / "junk.avi"
    p.write_bytes(b"not a video at all")
    with pytest.raises(SourceError, match="Could not open"):
        CaptureSource(SourceSpec.parse(str(p)))


@pytest.mark.parametrize("fps", [0, 0.05, 61, -1])
def test_max_fps_must_be_sensible(tmp_path, fps):
    p = write_video(tmp_path / "v.avi", n=2)
    with pytest.raises(SourceError):
        CaptureSource(SourceSpec.parse(str(p)), max_fps=fps)


def test_a_start_time_needs_a_zone(tmp_path):
    p = write_video(tmp_path / "v.avi", n=2)
    with pytest.raises(SourceError, match="time zone"):
        CaptureSource(SourceSpec.parse(str(p)), start=datetime(2026, 1, 1))


def test_closing_twice_is_harmless(tmp_path):
    p = write_video(tmp_path / "v.avi", n=2)
    src = CaptureSource(SourceSpec.parse(str(p)), start=START)
    src.close()
    src.close()


def test_a_live_source_uses_the_clock(tmp_path):
    p = write_video(tmp_path / "v.avi", n=3)
    spec = SourceSpec("stream", str(p))  # opens like a file, but is treated as live
    ticks = iter(START + timedelta(seconds=i) for i in range(100))
    src = CaptureSource(spec, clock=lambda: next(ticks))
    frames = list(src)
    src.close()
    assert 1 <= len(frames) <= 3
    assert all(a.ts < b.ts for a, b in zip(frames, frames[1:], strict=False))
    assert frames[0].ts >= START


def test_a_slow_live_consumer_gets_the_newest_picture_not_a_backlog(tmp_path, monkeypatch):
    class Fake:
        def __init__(self, target):
            self.i = 0

        def isOpened(self):
            return True

        def read(self):
            if self.i >= 60:
                return False, None
            self.i += 1
            time.sleep(0.005)
            return True, np.full((48, 64, 3), self.i, np.uint8)

        def release(self):
            pass

        def get(self, prop):
            return 0.0

    monkeypatch.setattr("shelfledger.vision.sources.cv2.VideoCapture", Fake)
    src = CaptureSource(SourceSpec("stream", "http://example.invalid/video"))
    seen = []
    for f in src:
        seen.append(int(f.image[0, 0, 0]))
        time.sleep(0.05)  # a slow consumer: 10 pictures arrive while it works
    src.close()
    assert seen == sorted(seen) and len(set(seen)) == len(seen)
    assert seen[-1] == 60  # it ends on the newest picture, not on an old one
    assert len(seen) < 30  # and it skipped the pictures it had no time for


def test_the_list_source_replays_what_it_was_given():
    fr = [TimedFrame(START, synthetic_frame())]
    src = ListSource(fr)
    assert list(src) == fr and list(src) == fr
    src.close()


def test_nms_drops_a_box_that_sits_inside_a_better_one():
    big, part = [0, 0, 10, 30], [1, 2, 9, 12]  # the part is 80 of 300 square units: IoU is low
    boxes = np.array([part, big], np.float32)
    scores = np.array([0.5, 0.9], np.float32)
    assert nms(boxes, scores, 0.5) == [1, 0]  # IoU alone keeps both
    assert nms(boxes, scores, 0.5, 0.8) == [1]  # contained rule drops the part


def test_nms_contain_rule_keeps_a_box_only_partly_inside():
    boxes = np.array([[0, 0, 10, 10], [5, 0, 20, 10]], np.float32)  # half of the second overlaps
    assert nms(boxes, np.array([0.9, 0.8], np.float32), 0.5, 0.8) == [0, 1]


def test_a_second_smaller_box_on_the_same_packet_is_not_a_second_item(tmp_path):
    rows = [(320, 320, 100, 300, 0.0, 0.9), (320, 250, 80, 100, 0.0, 0.6)]
    items = make(tmp_path, yolo(rows)).detect(frame())
    assert len(items) == 1 and items[0].score > 0.85
    off = make(tmp_path, yolo(rows), item_contain_max=1.0).detect(frame())
    assert len(off) == 2  # the rule can be switched off


def test_the_contain_rule_never_merges_people(tmp_path):
    rows = [(320, 320, 100, 300, 0.9, 0.0), (320, 250, 80, 100, 0.6, 0.0)]
    people = make(tmp_path, yolo(rows)).detect(frame())
    assert len(people) == 2  # a child standing in front of an adult is two people


def test_the_contain_limit_must_be_sensible(tmp_path):
    for bad in (0.0, -1.0, 1.5):
        with pytest.raises(EmbedError):
            make(tmp_path, yolo([(320, 320, 64, 64, 0.9, 0.0)]), item_contain_max=bad)


def test_a_detector_that_gives_only_the_winning_class_can_still_name_the_products(tmp_path):
    import uuid

    sku_a, sku_b = uuid.uuid4(), uuid.uuid4()
    out = np.array(
        [[[64, 128, 192, 384, 0.9, 1], [320, 320, 384, 384, 0.8, 2], [10, 10, 60, 60, 0.7, 0]]],
        np.float32,
    )
    p = constant_onnx(tmp_path / "m.onnx", out)
    det = OnnxDetector(
        p,
        sha256=sha(p),
        classes={0: "person", 1: "item", 2: "item"},
        layout="xyxy",
        products={1: sku_a, 2: sku_b},
    )
    found = {d.named[0][0]: d for d in det.detect(frame()) if d.role == "item"}
    assert set(found) == {sku_a, sku_b}
    assert found[sku_a].named[0][1] == pytest.approx(0.9)
    person = [d for d in det.detect(frame()) if d.role == "person"]
    assert person and person[0].named == ()


def test_a_product_the_detector_is_not_sure_of_stays_unnamed(tmp_path):
    import uuid

    sku = uuid.uuid4()
    out = np.array([[[64, 128, 192, 384, 0.4, 1], [320, 320, 384, 384, 0.9, 1]]], np.float32)
    p = constant_onnx(tmp_path / "m.onnx", out)
    det = OnnxDetector(
        p,
        sha256=sha(p),
        classes={0: "person", 1: "item"},
        layout="xyxy",
        products={1: sku},
        name_min_score=0.6,
    )
    names = sorted((d.score, d.named != ()) for d in det.detect(frame()))
    assert names == [(pytest.approx(0.4), False), (pytest.approx(0.9), True)]
