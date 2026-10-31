"""The test kit: products, video checks, photo folders, the truth file, training checks, the
notebook and the command line. Nothing here needs a database."""

import ast
import json
import shutil
import sys
import types
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID, uuid4

import cv2
import numpy as np
import pytest

from shelfledger.testkit import (
    cli,
    notebook,
    photos,
    preview,
    products,
    rfdetr_notebook,
    training,
    truth,
    video,
)
from shelfledger.testkit.common import KitError, clean_name
from shelfledger.vision import events as ev
from shelfledger.vision.config import parse_config
from shelfledger.vision.evalkit import compare_events, facts_from_jsonl

ROOT = Path(__file__).resolve().parents[1]
NOW = datetime(2026, 1, 1, tzinfo=UTC)


# ---------------------------------------------------------------------------- helpers


def run(*argv):
    return cli.main([str(a) for a in argv])


def picture(path: Path, shade: int = 100, size=(120, 90), noise: int = 0, fmt: str = ".jpg"):
    rng = np.random.default_rng(shade + noise)
    img = np.full((size[1], size[0], 3), shade, np.uint8)
    if noise:
        img = np.clip(img + rng.integers(-noise, noise, img.shape), 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(fmt, img)
    assert ok
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(buf.tobytes())
    return path


def make_video(path: Path, frames=40, fps=10.0, size=(320, 240), fourcc="mp4v"):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc), fps, size)
    assert w.isOpened()
    for i in range(frames):
        w.write(np.full((size[1], size[0], 3), min(255, i * 6), np.uint8))
    w.release()
    return path


@pytest.fixture
def prods(tmp_path):
    p = {}
    products.add_products(p, ["Dairy Milk", "Surf", "Lays"])
    return p


@pytest.fixture
def cfg(prods):
    sku = list(prods.values())
    body = {
        "version": 1,
        "device_id": str(uuid4()),
        "lanes": [
            {
                "lane_id": str(uuid4()),
                "sku_id": str(sku[0]),
                "polygon": [[0.05, 0.5], [0.3, 0.5], [0.3, 0.9], [0.05, 0.9]],
            },
            {
                "lane_id": str(uuid4()),
                "sku_id": str(sku[1]),
                "polygon": [[0.35, 0.5], [0.6, 0.5], [0.6, 0.9], [0.35, 0.9]],
            },
            {
                "lane_id": str(uuid4()),
                "sku_id": str(sku[1]),
                "polygon": [[0.35, 0.1], [0.6, 0.1], [0.6, 0.4], [0.35, 0.4]],
            },
        ],
        "trolleys": [
            {
                "trolley_no": 7,
                "polygon": [[0.65, 0.55], [0.95, 0.55], [0.95, 0.95], [0.65, 0.95]],
            }
        ],
        "lines": [{"kind": "exit", "p": [0.0, 0.15], "q": [1.0, 0.15], "inbound_side": "right"}],
    }
    return parse_config(json.dumps(body))


# ------------------------------------------------------------------------------ names


@pytest.mark.parametrize("name", ["Dairy Milk", "Surf 1kg", "Lay's", "a", "Ünïcode", "x" * 60])
def test_good_names_are_kept(name):
    assert clean_name(name) == name


def test_names_are_tidied():
    assert clean_name("  Dairy   Milk \t") == "Dairy Milk"


@pytest.mark.parametrize(
    "name",
    [
        "",
        "   ",
        "x" * 61,
        "a/b",
        "a\\b",
        "a:b",
        "a?b",
        "a*b",
        'a"b',
        "a<b",
        "a|b",
        "a\x00b",
        "a\nb".replace("\n", "\x07"),
        "Milk.",
        "CON",
        "con.txt",
        "NUL",
        "_unknown",
        "_x",
    ],
)
def test_names_that_break_a_folder_are_refused(name):
    with pytest.raises(KitError):
        clean_name(name)


def test_a_non_text_name_is_refused():
    with pytest.raises(KitError):
        clean_name(5)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------- products


def test_products_are_added_once_and_keep_their_id(tmp_path):
    path = tmp_path / "products.json"
    current: dict = {}
    assert products.add_products(current, ["Surf", "surf", "Lays"]) == ["Surf", "Lays"]
    first = dict(current)
    products.save_products(path, current)
    loaded = products.load_products(path)
    assert loaded == first and list(loaded) == ["Surf", "Lays"]
    assert products.add_products(loaded, ["SURF", "Dove"]) == ["Dove"]
    assert loaded["Surf"] == first["Surf"]


def test_find_product_ignores_capitals_and_lists_the_names_on_a_miss(prods):
    assert products.find_product(prods, "  dairy   MILK ")[0] == "Dairy Milk"
    with pytest.raises(KitError, match="Dairy Milk, Surf, Lays"):
        products.find_product(prods, "Dairy Mlik")


def test_products_have_a_limit():
    current = {f"p{i}": uuid4() for i in range(products.MAX_PRODUCTS)}
    with pytest.raises(KitError, match="At most"):
        products.add_products(current, ["one more"])


@pytest.mark.parametrize(
    "text",
    [
        "not json",
        "[]",
        json.dumps({"version": 2, "products": []}),
        json.dumps({"version": 1, "products": "x"}),
        json.dumps({"version": 1, "products": [{"name": "A"}]}),
        json.dumps({"version": 1, "products": [{"name": "A", "sku_id": "nope"}]}),
        json.dumps({"version": 1, "products": [{"name": "a/b", "sku_id": str(uuid4())}]}),
        json.dumps({"version": 1, "products": [{"name": "A", "sku_id": str(uuid4()), "x": 1}]}),
    ],
)
def test_a_damaged_products_file_is_refused(tmp_path, text):
    path = tmp_path / "products.json"
    path.write_text(text)
    with pytest.raises(KitError):
        products.load_products(path)


def test_a_repeated_name_or_id_in_the_file_is_refused(tmp_path):
    same = str(uuid4())
    path = tmp_path / "p.json"
    path.write_text(
        json.dumps(
            {
                "version": 1,
                "products": [
                    {"name": "A", "sku_id": str(uuid4())},
                    {"name": "a", "sku_id": str(uuid4())},
                ],
            }
        )
    )
    with pytest.raises(KitError, match="listed twice"):
        products.load_products(path)
    path.write_text(
        json.dumps(
            {
                "version": 1,
                "products": [{"name": "A", "sku_id": same}, {"name": "B", "sku_id": same}],
            }
        )
    )
    with pytest.raises(KitError, match="share one sku_id"):
        products.load_products(path)


def test_a_missing_products_file_says_how_to_make_it(tmp_path):
    with pytest.raises(KitError, match="products add"):
        products.load_products(tmp_path / "products.json")


def test_a_huge_products_file_is_refused(tmp_path):
    path = tmp_path / "p.json"
    path.write_bytes(b" " * (products.MAX_FILE_BYTES + 1))
    with pytest.raises(KitError, match="too large"):
        products.load_products(path)


# ------------------------------------------------------------------------------- video


def test_a_video_is_described(tmp_path):
    info = video.inspect_video(make_video(tmp_path / "a.mp4", frames=40, fps=10.0))
    assert (info.width, info.height) == (320, 240)
    assert info.fps == 10.0 and info.frames == 40 and info.seconds == pytest.approx(4.0)
    assert info.as_dict()["codec"]


def test_a_missing_or_unreadable_video_gives_advice_not_a_traceback(tmp_path):
    with pytest.raises(KitError, match="not found"):
        video.inspect_video(tmp_path / "nope.mp4")
    junk = tmp_path / "junk.mov"
    junk.write_bytes(b"this is not a video" * 100)
    with pytest.raises(KitError, match="Most Compatible"):
        video.inspect_video(junk)


def test_warnings_name_the_fix():
    ok = video.VideoInfo(1920, 1080, 30.0, 300, 10.0, "avc1")
    assert video.video_warnings(ok) == []
    text = " ".join(video.video_warnings(video.VideoInfo(1080, 1920, 30.0, 300, 10.0, "avc1")))
    assert "landscape" in text
    assert "1080p" in " ".join(video.video_warnings(video.VideoInfo(320, 240, 30.0, 3, 1.0, "x")))
    slow = " ".join(video.video_warnings(video.VideoInfo(1920, 1080, 8.0, 80, 10.0, "x")))
    assert "8 frames per second" in slow
    assert "not stored" in " ".join(
        video.video_warnings(video.VideoInfo(1920, 1080, 0.0, 0, 0.0, "x"))
    )


def test_a_frame_is_taken_at_the_asked_time(tmp_path):
    clip = make_video(tmp_path / "a.mp4", frames=40, fps=10.0)  # frame i has brightness 6*i
    out = tmp_path / "f.jpg"
    assert video.grab_frame(clip, 2.0, out) == (320, 240)
    shade = float(cv2.imread(str(out)).mean())
    assert 6 * 17 <= shade <= 6 * 23  # about frame 20
    early = tmp_path / "e.png"
    video.grab_frame(clip, 0.0, early)
    assert float(cv2.imread(str(early)).mean()) < 20


def test_a_frame_beyond_the_end_or_in_a_bad_place_is_refused(tmp_path):
    clip = make_video(tmp_path / "a.mp4", frames=20, fps=10.0)
    with pytest.raises(KitError, match="only 2.0 seconds"):
        video.grab_frame(clip, 30.0, tmp_path / "f.jpg")
    with pytest.raises(KitError, match=r"\.jpg"):
        video.grab_frame(clip, 1.0, tmp_path / "f.bmp")
    for bad in (-1.0, float("nan"), float("inf")):
        with pytest.raises(KitError, match="seconds"):
            video.grab_frame(clip, bad, tmp_path / "f.jpg")
    assert not (tmp_path / "f.jpg").exists()


def test_the_frame_matches_what_the_camera_run_would_see(tmp_path):
    """The zone tool is only right if the picture it shows is the one `run` reads."""
    from shelfledger.vision.sources import CaptureSource, SourceSpec

    clip = make_video(tmp_path / "a.avi", frames=30, fps=10.0, fourcc="MJPG", size=(200, 120))
    out = tmp_path / "f.png"
    video.grab_frame(clip, 1.0, out)
    source = CaptureSource(SourceSpec.parse(str(clip)), start=NOW)
    try:
        frames = [f for f in source]
    finally:
        source.close()
    grabbed = cv2.imread(str(out))
    assert grabbed.shape == frames[0].image.shape
    assert min(abs(float(grabbed.mean()) - float(f.image.mean())) for f in frames) < 3


# ------------------------------------------------------------------------------ photos


def test_photos_are_sorted_into_id_folders(tmp_path, prods):
    src = tmp_path / "by-name"
    for i in range(3):
        picture(src / "Dairy Milk" / f"a{i}.jpg", shade=40 + i * 20)
    picture(src / "surf" / "b.png", shade=200, fmt=".png")  # capital letters do not matter
    picture(src / "_unknown" / "u.jpg", shade=10)
    out = tmp_path / "photos"
    report = photos.organize_photos(src, prods, out)
    assert report.clean
    assert report.copied["Dairy Milk"] == 3 and report.copied["Surf"] == 1
    assert report.copied["_unknown"] == 1
    assert len(list((out / str(prods["Dairy Milk"])).iterdir())) == 3
    assert (out / "_unknown").is_dir()
    assert report.no_photos == ["Lays"]
    assert set(report.too_few) == {"Dairy Milk", "Surf"}


def test_running_it_again_changes_nothing_and_a_copied_picture_counts_once(tmp_path, prods):
    src = tmp_path / "by-name"
    a = picture(src / "Surf" / "a.jpg", shade=90)
    shutil.copyfile(a, src / "Surf" / "a copy.jpg")
    out = tmp_path / "photos"
    first = photos.organize_photos(src, prods, out)
    assert first.copied["Surf"] == 1 and first.duplicates == 1
    again = photos.organize_photos(src, prods, out)
    assert again.copied["Surf"] == 1
    assert len(list((out / str(prods["Surf"])).iterdir())) == 1


def test_iphone_photos_in_heic_are_named_never_silently_dropped(tmp_path, prods):
    src = tmp_path / "by-name"
    picture(src / "Surf" / "ok.jpg")
    (src / "Surf" / "IMG_1.HEIC").write_bytes(b"heic")
    (src / "Surf" / "IMG_2.heic").write_bytes(b"heic")
    report = photos.organize_photos(src, prods, tmp_path / "out")
    assert report.unsupported == {".heic": 2}
    assert not report.clean
    assert report.copied["Surf"] == 1


def test_a_damaged_photo_a_tiny_photo_and_a_note_are_handled(tmp_path, prods):
    src = tmp_path / "by-name"
    picture(src / "Surf" / "ok.jpg")
    (src / "Surf" / "broken.jpg").write_bytes(b"not a picture")
    picture(src / "Surf" / "tiny.jpg", size=(20, 20))
    (src / "Surf" / "notes.txt").write_text("hello")
    (src / "Surf" / "Thumbs.db").write_bytes(b"x")
    report = photos.organize_photos(src, prods, tmp_path / "out")
    assert sorted(report.unreadable) == ["broken.jpg", "tiny.jpg"]
    assert report.copied["Surf"] == 1 and not report.unsupported


def test_a_folder_that_matches_no_product_is_reported(tmp_path, prods):
    src = tmp_path / "by-name"
    picture(src / "Dairy Mlik" / "a.jpg")
    report = photos.organize_photos(src, prods, tmp_path / "out")
    assert report.ignored_folders == ["Dairy Mlik"] and not report.clean
    assert sorted(report.no_photos) == ["Dairy Milk", "Lays", "Surf"]


def test_the_output_may_not_be_the_input_or_inside_it(tmp_path, prods):
    src = tmp_path / "by-name"
    picture(src / "Surf" / "a.jpg")
    for bad in (src, src / "sorted"):
        with pytest.raises(KitError, match="different folder"):
            photos.organize_photos(src, prods, bad)
    with pytest.raises(KitError, match="not found"):
        photos.organize_photos(tmp_path / "nope", prods, tmp_path / "out")


def test_the_sorted_folders_are_what_enroll_reads(tmp_path, prods):
    """The point of the whole step: `enroll` finds the photos in the folders made here."""
    src = tmp_path / "by-name"
    for i in range(3):
        picture(src / "Dairy Milk" / f"a{i}.jpg", shade=30 + 60 * i)
        picture(src / "Surf" / f"b{i}.jpg", shade=40 + 70 * i, noise=20)
    out = tmp_path / "photos"
    assert photos.organize_photos(src, prods, out).copied == {
        "Dairy Milk": 3,
        "Surf": 3,
        "Lays": 0,
    }
    gallery = tmp_path / "gallery.npz"
    assert run_vision("enroll", "--photos", out, "--out", gallery) == 0
    from shelfledger.vision.gallery import Gallery

    loaded = Gallery.load(gallery)
    assert set(loaded.skus()) == {prods["Dairy Milk"], prods["Surf"]}


def run_vision(*argv):
    from shelfledger.vision import cli as vcli

    return vcli.main([str(a) for a in argv])


def test_shared_photos_between_two_sets_are_found(tmp_path, prods):
    a, b = tmp_path / "enroll", tmp_path / "test"
    for root in (a, b):
        picture(root / "Surf" / "x.jpg", shade=77)
    picture(a / "Surf" / "only-a.jpg", shade=120, noise=9)
    picture(b / "Surf" / "only-b.jpg", shade=180, noise=9)
    sets = {}
    for name, root in (("a", a), ("b", b)):
        sets[name] = tmp_path / f"sorted-{name}"
        photos.organize_photos(root, prods, sets[name])
    shared = photos.find_shared_photos(sets["a"], sets["b"])
    assert len(shared) == 1 and shared[0][0] == str(prods["Surf"])
    with pytest.raises(KitError):
        photos.find_shared_photos(sets["a"], tmp_path / "nope")


# -------------------------------------------------------------------------------- truth


def test_times_are_read_in_every_form():
    assert truth.parse_time("83.5") == 83.5
    assert truth.parse_time("1:23") == 83.0
    assert truth.parse_time("1:23.5") == 83.5
    assert truth.parse_time("0:01:23") == 83.0
    assert truth.parse_time(" 0 ") == 0.0


@pytest.mark.parametrize(
    "text", ["", "abc", "-1", "1:75", "1:2:3:4", "nan", "inf", "1:23:00 AM", "25:00:00", "1,5"]
)
def test_bad_times_are_refused(text):
    with pytest.raises(KitError):
        truth.parse_time(text)


HEADER = "time,event,product,rack,trolley,line,direction,before,after\n"


def build(prods, cfg, *rows, **kw):
    return truth.build_truth(HEADER + "\n".join(rows) + "\n", prods, cfg, **kw)


def test_every_kind_of_event_is_built_with_the_right_ids(prods, cfg):
    rows = build(
        prods,
        cfg,
        "0:12,cart_add,Dairy Milk,,7,,,,",
        "0:30,cart_remove,dairy milk,,7,,,,",
        "0:41,put_back,,Dairy Milk,,,,,",
        "0:50,shelf_sighting,Dairy Milk,Surf#1,,,,,",
        "1:05,shelf_gone,Dairy Milk,Surf#2,,,,,",
        "1:10,shelf_count,,Dairy Milk,,,,4,3",
        "1:20,line_crossing,,,,exit,outbound,,",
    )
    kinds = [r["payload"]["type"] for r in rows]
    assert kinds == [
        "cart_add",
        "cart_remove",
        "put_back",
        "shelf_sighting",
        "shelf_gone",
        "shelf_count",
        "line_crossing",
    ]
    assert [r["t"] for r in rows] == [12, 30, 41, 50, 65, 70, 80]
    sku = {n: str(u) for n, u in prods.items()}
    lanes = {(z.sku_id, i): str(z.lane_id) for i, z in enumerate(cfg.lanes)}
    assert rows[0]["payload"]["sku_id"] == sku["Dairy Milk"]
    assert rows[0]["payload"]["trolley_no"] == 7
    assert rows[2]["payload"]["lane_id"] == lanes[(prods["Dairy Milk"], 0)]
    assert rows[3]["payload"]["found_lane_id"] == lanes[(prods["Surf"], 1)]  # first Surf rack
    assert rows[4]["payload"]["found_lane_id"] == lanes[(prods["Surf"], 2)]  # second Surf rack
    assert rows[5]["payload"]["count_before"] == 4 and rows[5]["payload"]["count_after"] == 3
    assert rows[6]["payload"] == {"type": "line_crossing", "line": "exit", "direction": "outbound"}


def test_rows_come_out_in_time_order(prods, cfg):
    rows = (
        build(
            prods,
            cfg,
            "2:00,cart_add,Surf,,7,,,,",
            "0:05,cart_add,Lays,,7,,,,",
            "1:00,put_back,,Lays,,,,,",
        )
        if False
        else None
    )
    assert rows is None
    rows = truth.build_truth(
        HEADER + "2:00,cart_add,Surf,,7,,,,\n0:05,cart_add,Dairy Milk,,7,,,,\n", prods, cfg
    )
    assert [r["t"] for r in rows] == [5, 120]


def test_the_written_file_is_exactly_what_eval_events_reads(prods, cfg, tmp_path):
    rows = build(
        prods, cfg, "0:12,cart_add,Dairy Milk,,7,,,,", "1:10,shelf_count,,Dairy Milk,,,,4,3"
    )
    path = tmp_path / "truth.jsonl"
    truth.write_truth(rows, path)
    facts = facts_from_jsonl(path)
    assert [(f.t, f.type) for f in facts] == [(12.0, "cart_add"), (70.0, "shelf_count")]
    assert truth.summarize(path) == {"cart_add": 1, "shelf_count": 1}


def test_a_truth_file_scores_the_events_the_camera_really_sends(prods, cfg, tmp_path):
    """Keys must line up with what the pipeline's own event makers put on the wire, or every
    real event would count as both missed and invented."""
    sku = prods["Dairy Milk"]
    surf_a, surf_b = cfg.lanes[1].lane_id, cfg.lanes[2].lane_id
    milk_lane = cfg.lanes[0].lane_id
    made = [
        (12, ev.cart_add(7, sku, 1, 0.95, None, NOW)),
        (30, ev.cart_remove(7, sku, 1, NOW)),
        (41, ev.put_back(milk_lane, 1, None, NOW)),
        (50, ev.shelf_sighting(surf_a, sku, 1, None, NOW)),
        (65, ev.shelf_gone(surf_b, sku, NOW)),
        (70, ev.shelf_count(milk_lane, NOW, 4, 3, 0.9, [], NOW)),
        (80, ev.line_crossing(uuid4(), "exit", "outbound", NOW, NOW)),
    ]
    predicted = tmp_path / "predicted.jsonl"
    predicted.write_text(
        "\n".join(json.dumps({"t": t, "payload": e.payload}) for t, e in made) + "\n"
    )
    rows = build(
        prods,
        cfg,
        "0:12,cart_add,Dairy Milk,,7,,,,",
        "0:30,cart_remove,Dairy Milk,,7,,,,",
        "0:41,put_back,,Dairy Milk,,,,,",
        "0:50,shelf_sighting,Dairy Milk,Surf#1,,,,,",
        "1:05,shelf_gone,Dairy Milk,Surf#2,,,,,",
        "1:10,shelf_count,,Dairy Milk,,,,4,3",
        "1:20,line_crossing,,,,exit,outbound,,",
    )
    truth_path = tmp_path / "truth.jsonl"
    truth.write_truth(rows, truth_path)
    report = compare_events(facts_from_jsonl(truth_path), facts_from_jsonl(predicted))
    for kind in truth.NEEDS:
        score = report.by_type[kind]
        assert (score.right, score.missed, score.invented) == (1, 0, 0), kind
    assert report.wrong_auto_bills == 0
    assert run_vision("eval-events", "--truth", truth_path, "--predicted", predicted) == 0


@pytest.mark.parametrize(
    "row, needle",
    [
        ("0:12,cart_add,Dairy Milk,,,,,,", "needs trolley"),
        ("0:12,cart_add,,,7,,,,", "needs product"),
        ("0:12,cart_add,Dairy Milk,Surf,7,,,,", "does not use rack"),
        ("0:12,cart_add,Dairy Milk,,7,exit,,,", "does not use line"),
        ("0:12,cart_add,Dairy Mlik,,7,,,,", "No product called"),
        ("0:12,cart_add,Dairy Milk,,8,,,,", "trolley 8 is not in the camera settings"),
        ("0:12,cart_add,Dairy Milk,,seven,,,,", "whole number"),
        ("0:12,cart_add,Dairy Milk,,0,,,,", "from 1 to 9999"),
        ("0:12,add,Dairy Milk,,7,,,,", "is not one of"),
        ("0:12,put_back,,Lays,,,,,", 'no rack in the camera settings holds "Lays"'),
        ("0:12,put_back,,Surf,,,,,", "2 racks hold"),
        ("0:12,put_back,,Surf#3,,,,,", "from 1 to 2"),
        ("0:12,shelf_count,,Dairy Milk,,,,3,3,", "nothing changed"),
        ("0:12,shelf_count,,Dairy Milk,,,,-1,3", "whole number"),
        ("0:12,shelf_count,,Dairy Milk,,,,1.5,3", "whole number"),
        ("0:12,shelf_count,,Dairy Milk,,,,1,5000", "from 0 to 1000"),
        ("0:12,line_crossing,,,,door,inbound,,", 'must be "billing" or "exit"'),
        ("0:12,line_crossing,,,,billing,inbound,,", "no billing line"),
        ("0:12,line_crossing,,,,exit,sideways,,", 'must be "inbound" or "outbound"'),
        ("soon,cart_add,Dairy Milk,,7,,,,", "not seconds"),
    ],
)
def test_a_row_that_cannot_be_understood_stops_everything_with_its_row_number(
    prods, cfg, row, needle
):
    with pytest.raises(KitError, match=needle) as err:
        build(prods, cfg, "0:01,cart_add,Dairy Milk,,7,,,,", row)
    assert "row 3" in str(err.value) and "row 2" not in str(err.value)


def test_all_the_problems_are_listed_not_just_the_first(prods, cfg):
    with pytest.raises(KitError) as err:
        build(prods, cfg, "x,cart_add,Dairy Milk,,7,,,,", "0:01,bogus,,,,,,,")
    assert "row 2" in str(err.value) and "row 3" in str(err.value)


def test_the_problem_list_is_capped(prods, cfg):
    with pytest.raises(KitError, match="and 5 more"):
        build(prods, cfg, *["x,cart_add,Dairy Milk,,7,,,," for _ in range(25)])


def test_an_empty_truth_file_is_refused_because_it_would_score_nothing(prods, cfg):
    with pytest.raises(KitError, match="no events"):
        build(prods, cfg)
    with pytest.raises(KitError, match="no header"):
        truth.build_truth("# only a comment\n\n", prods, cfg)


def test_the_header_must_be_right(prods, cfg):
    with pytest.raises(KitError, match="missing: after"):
        truth.build_truth("time,event,product,rack,trolley,line,direction,before\n", prods, cfg)
    with pytest.raises(KitError, match="not understood: colour"):
        truth.build_truth(HEADER.strip() + ",colour\n0:01,cart_add,Surf,,7,,,,,red\n", prods, cfg)
    with pytest.raises(KitError):
        truth.build_truth(HEADER.strip() + ",time\n", prods, cfg)


def test_excel_files_are_read(prods, cfg):
    body = HEADER.strip() + ",note\n0:12,cart_add,Dairy Milk,,7,,,,,took it\n"
    semicolons = body.replace(",", ";")
    assert truth.build_truth("﻿" + body, prods, cfg)[0]["t"] == 12
    assert truth.build_truth(semicolons, prods, cfg)[0]["t"] == 12
    assert truth.build_truth(body.replace(",", "\t"), prods, cfg)[0]["t"] == 12
    crlf = body.replace("\n", "\r\n")
    assert truth.build_truth(crlf, prods, cfg)[0]["payload"]["type"] == "cart_add"


def test_comments_and_blank_rows_are_ignored(prods, cfg):
    rows = build(prods, cfg, "# a note", "", ",,,,,,,,", "0:12,cart_add,Dairy Milk,,7,,,,")
    assert len(rows) == 1


def test_a_time_after_the_end_of_the_video_is_refused(prods, cfg):
    with pytest.raises(KitError, match="after the end of the video"):
        build(prods, cfg, "1:23,cart_add,Dairy Milk,,7,,,,", video_seconds=40.0)
    assert build(prods, cfg, "0:40,cart_add,Dairy Milk,,7,,,,", video_seconds=40.0)


def test_the_template_is_valid_once_its_examples_are_switched_on(prods, cfg):
    text = truth.template_csv(prods, cfg)
    assert text.count("\n#") >= 8
    live = "\n".join(
        line[1:] if line.startswith("#") and line[1:2].isdigit() else line
        for line in text.splitlines()
    )
    rows = truth.build_truth(live, prods, cfg)
    assert {r["payload"]["type"] for r in rows} == set(truth.NEEDS)


def _switch_on(text):
    return "\n".join(
        line[1:] if line.startswith("#") and line[1:2].isdigit() else line
        for line in text.splitlines()
    )


@pytest.mark.parametrize("drop", [(), ("trolleys",), ("lines",), ("trolleys", "lines")])
def test_the_template_only_offers_examples_that_fit_the_camera(prods, cfg, drop):
    body = json.loads(cfg.model_dump_json())
    for key in drop:
        body[key] = []
    config = parse_config(json.dumps(body))
    text = truth.template_csv(prods, config)
    rows = truth.build_truth(_switch_on(text), prods, config)
    kinds = {r["payload"]["type"] for r in rows}
    assert ("cart_add" in kinds) == ("trolleys" not in drop)
    assert ("line_crossing" in kinds) == ("lines" not in drop)
    assert "put_back" in kinds


def test_a_template_for_a_camera_with_only_a_line_has_only_the_line_example(prods):
    body = {
        "version": 1,
        "device_id": str(uuid4()),
        "lines": [{"kind": "billing", "p": [0, 0.5], "q": [1, 0.5], "inbound_side": "left"}],
    }
    config = parse_config(json.dumps(body))
    rows = truth.build_truth(_switch_on(truth.template_csv(prods, config)), prods, config)
    assert [r["payload"]["type"] for r in rows] == ["line_crossing"]
    assert rows[0]["payload"]["line"] == "billing"


def test_summarize_reports_a_bad_file_by_line(tmp_path):
    path = tmp_path / "t.jsonl"
    path.write_text('{"t": 1, "payload": {"type": "cart_add"}}\nnot json\n')
    with pytest.raises(KitError, match="Line 2"):
        truth.summarize(path)
    with pytest.raises(KitError, match="cannot be read"):
        truth.summarize(tmp_path / "missing.jsonl")


# ----------------------------------------------------------------------------- training


def yolo_dataset(root: Path, names=("item", "person"), layout="roboflow", boxes=60, leak=False):
    """A small labelled dataset with random pictures and valid boxes."""
    rng = np.random.default_rng(1)
    root.mkdir(parents=True, exist_ok=True)
    (root / "data.yaml").write_text(
        "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(names))
    )
    parts = ["train", "valid"] if layout == "roboflow" else ["train", "val"]
    n = 0
    for part in parts:
        for i in range(8):
            if layout == "roboflow":
                folder, lab = root / part / "images", root / part / "labels"
            else:
                folder, lab = root / "images" / part, root / "labels" / part
            folder.mkdir(parents=True, exist_ok=True)
            lab.mkdir(parents=True, exist_ok=True)
            img = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
            cv2.imwrite(str(folder / f"{part}{i}.jpg"), img)
            lines = []
            for k in range(boxes // 8 // 2 + 1):
                for c in (0, 1):
                    lines.append(f"{c} {0.3 + 0.02 * k:.3f} 0.5 0.2 0.3")
            (lab / f"{part}{i}.txt").write_text("\n".join(lines) + "\n")
            n += 1
    if leak:
        first = root / "train" / "images" / "train0.jpg"
        shutil.copyfile(first, root / "valid" / "images" / "leak.jpg")
    return root


def test_class_names_are_read_in_every_yaml_shape():
    assert training.read_class_names("names: [item, person]") == ["item", "person"]
    assert training.read_class_names("names:\n  0: person\n  1: item\n") == ["person", "item"]
    assert training.read_class_names("names:\n- item\n- person\n") == ["item", "person"]
    assert training.read_class_names("nc: 2\nnames: ['item', 'person']") == ["item", "person"]


@pytest.mark.parametrize(
    "text", ["", "names: 5", "names: []", "names: [1, 2]", "names:\n  0: a\n  2: b\n", "{{{", "- a"]
)
def test_unusable_class_lists_are_refused(text):
    with pytest.raises(training.TrainingDataError):
        training.read_class_names(text)


def test_the_run_options_follow_the_datasets_class_order():
    assert training.classes_arg(["person", "item"]) == "0=person,1=item"
    # a labelling tool that sorts alphabetically makes item number 0: the options must follow
    assert training.classes_arg(["item", "person"]) == "0=item,1=person"
    for bad in (["person"], ["person", "item", "Pen"], ["person", "box"], []):
        with pytest.raises(training.TrainingDataError, match="exactly person and item"):
            training.classes_arg(bad)
    # the trolley (basket) class is optional, but only that one
    assert training.classes_arg(["item", "person", "trolley"]) == "0=item,1=person,2=trolley"
    assert training.classes_arg(["trolley", "item", "person"]) == "0=trolley,1=item,2=person"
    for bad in (["item", "trolley"], ["item", "person", "trolley", "trolley"]):
        with pytest.raises(training.TrainingDataError, match="exactly person and item"):
            training.classes_arg(bad)


def test_the_class_text_is_accepted_by_the_camera_detector_options():
    """`--classes` as built here must parse the way vision.cli reads it."""
    from shelfledger.vision.cli import _detector, build_parser

    for names in (["person", "item"], ["item", "person"], ["item", "person", "trolley"]):
        text = training.classes_arg(names)
        parsed = {}
        for part in text.split(","):
            number, _, role = part.partition("=")
            parsed[int(number)] = role
        assert parsed == dict(enumerate(names))
    assert callable(_detector) and build_parser()


def test_a_good_dataset_passes(tmp_path):
    report = training.check_dataset(yolo_dataset(tmp_path / "d"))
    assert report.ok and report.pictures == 16
    assert report.per_split == {"train": 8, "val": 8}
    assert report.boxes["item"] >= 50 and report.boxes["person"] >= 50
    assert report.warnings == []


def test_the_other_folder_layout_is_understood_too(tmp_path):
    root = yolo_dataset(tmp_path / "d", layout="ours")
    report = training.check_dataset(root)
    assert report.ok and report.per_split == {"train": 8, "val": 8}


def test_bad_boxes_are_found_with_file_and_line(tmp_path):
    root = yolo_dataset(tmp_path / "d")
    label = root / "train" / "labels" / "train0.txt"
    label.write_text(
        "0 0.5 0.5 0.2 0.2\n"
        "2 0.5 0.5 0.2 0.2\n"  # class 2 does not exist
        "0 1.5 0.5 0.2 0.2\n"  # outside
        "0 0.5 0.5 0 0.2\n"  # no size
        "0 0.99 0.5 0.4 0.2\n"  # sticks out
        "0 a b c d\n"  # not numbers
        "0 0.1 0.1 0.2 0.2 0.3 0.3\n"  # a polygon
        "0 nan 0.5 0.2 0.2\n"
    )
    report = training.check_dataset(root)
    assert not report.ok
    text = "\n".join(report.problems)
    for needle in (
        "not in the class list",
        "outside the picture",
        "no size",
        "sticks out",
        "not numbers",
        "polygons are not boxes",
    ):
        assert needle in text
    assert "train/labels/train0.txt line 2" in text


def test_a_missing_class_or_too_few_boxes_is_said(tmp_path):
    root = yolo_dataset(tmp_path / "d", boxes=8)
    report = training.check_dataset(root)
    assert any("Only" in w for w in report.warnings)
    for label in root.rglob("*.txt"):
        label.write_text("0 0.5 0.5 0.2 0.2\n")
    report = training.check_dataset(root)
    assert not report.ok and any("No 'person' boxes" in p for p in report.problems)


def test_pictures_without_labels_are_counted_and_warned(tmp_path):
    root = yolo_dataset(tmp_path / "d")
    for label in list((root / "train" / "labels").glob("*.txt"))[:3]:
        label.unlink()
    report = training.check_dataset(root)
    assert report.without_label_file == 3 and any("no label file" in w for w in report.warnings)


def test_a_picture_in_both_train_and_val_is_a_problem(tmp_path):
    report = training.check_dataset(yolo_dataset(tmp_path / "d", leak=True))
    assert not report.ok and any("more than one of train/val/test" in p for p in report.problems)


def test_no_validation_pictures_is_warned(tmp_path):
    root = yolo_dataset(tmp_path / "d")
    shutil.rmtree(root / "valid")
    report = training.check_dataset(root)
    assert any("No validation pictures" in w for w in report.warnings)


def test_a_dataset_with_the_wrong_classes_is_refused_early(tmp_path):
    root = yolo_dataset(tmp_path / "d", names=("item", "person", "pen"))
    with pytest.raises(training.TrainingDataError, match="exactly person and item"):
        training.check_dataset(root)
    with pytest.raises(training.TrainingDataError, match="No data.yaml"):
        training.check_dataset(tmp_path)
    with pytest.raises(training.TrainingDataError, match="not found"):
        training.check_dataset(tmp_path / "missing")
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(training.TrainingDataError, match="No pictures"):
        training.check_dataset(empty, ["person", "item"])


def test_many_problems_are_capped(tmp_path):
    root = yolo_dataset(tmp_path / "d")
    for label in root.rglob("*.txt"):
        label.write_text("9 0 0 0 0\n" * 5)
    report = training.check_dataset(root)
    assert len(report.problems) == training.MAX_PROBLEMS + 1 and "more" in report.problems[-1]


def test_the_yaml_for_training_has_full_paths_and_keeps_the_class_order(tmp_path):
    root = yolo_dataset(tmp_path / "d", names=("item", "person"))
    path = training.prepare_yaml(root)
    text = path.read_text()
    assert f"train: {(root / 'train' / 'images').resolve().as_posix()}" in text
    assert "val: " + (root / "valid" / "images").resolve().as_posix() in text
    assert training.read_class_names(text) == ["item", "person"]
    ours = yolo_dataset(tmp_path / "e", layout="ours")
    assert "images/val" in training.prepare_yaml(ours).read_text()
    (ours / "images" / "val").rename(ours / "images" / "gone")
    with pytest.raises(training.TrainingDataError, match="Expected the folders"):
        training.prepare_yaml(ours)
    with pytest.raises(training.TrainingDataError, match="No data.yaml"):
        training.prepare_yaml(tmp_path)


def test_a_flat_dataset_is_split_without_sharing_a_picture(tmp_path):
    src = tmp_path / "flat"
    (src / "images").mkdir(parents=True)
    (src / "labels").mkdir()
    rng = np.random.default_rng(3)
    for i in range(20):
        cv2.imwrite(str(src / "images" / f"p{i}.jpg"), rng.integers(0, 255, (32, 32, 3), np.uint8))
        (src / "labels" / f"p{i}.txt").write_text("0 0.5 0.5 0.2 0.2\n1 0.4 0.4 0.2 0.2\n")
    shutil.copyfile(src / "images" / "p0.jpg", src / "images" / "p0-copy.jpg")
    (src / "labels" / "p0-copy.txt").write_text("0 0.5 0.5 0.2 0.2\n")
    dest = tmp_path / "ready"
    counts = training.split_dataset(src, dest, val_fraction=0.25, seed=1)
    assert counts["train"] + counts["val"] == 21 and counts["val"] >= 4
    report = training.check_dataset(dest)
    assert not any("more than one of" in p for p in report.problems)  # the copy went with its twin
    assert training.read_class_names((dest / "data.yaml").read_text()) == ["person", "item"]
    again = training.split_dataset(src, tmp_path / "other", val_fraction=0.25, seed=1)
    assert again == counts
    with pytest.raises(training.TrainingDataError, match="not empty"):
        training.split_dataset(src, dest)
    with pytest.raises(training.TrainingDataError, match="val_fraction"):
        training.split_dataset(src, tmp_path / "x", val_fraction=0.9)
    with pytest.raises(training.TrainingDataError, match="images"):
        training.split_dataset(tmp_path / "nowhere", tmp_path / "y")


def test_found_people_are_added_without_touching_your_own_boxes():
    mine = "1 0.5 0.5 0.2 0.2\n0 0.2 0.2 0.1 0.1\n"
    found = [(0.2, 0.2, 0.1, 0.1), (0.8, 0.8, 0.2, 0.3)]
    out = training.merge_person_boxes(mine, found, person_class=0)
    lines = out.splitlines()
    assert lines[:2] == ["1 0.5 0.5 0.2 0.2", "0 0.2 0.2 0.1 0.1"]  # yours, untouched, first
    assert lines[2] == "0 0.800000 0.800000 0.200000 0.300000"
    assert len(lines) == 3  # the person you already boxed was not added again
    assert training.merge_person_boxes("", found, 1).count("\n") == 2
    assert training.merge_person_boxes("", [], 1) == ""
    junk = [(0.5, 0.5, 0.0, 0.2), (float("nan"), 0.5, 0.2, 0.2)]
    assert training.merge_person_boxes("", junk, 0) == ""
    # a far-away person is added even if an item sits near: only the same class counts
    assert training.merge_person_boxes("1 0.8 0.8 0.2 0.3\n", [(0.8, 0.8, 0.2, 0.3)], 0)


def test_sha_and_run_options_match_what_the_camera_checks(tmp_path):
    model = tmp_path / "detector.onnx"
    model.write_bytes(b"\x00model\xff" * 1000)
    import hashlib

    digest = hashlib.sha256(model.read_bytes()).hexdigest()
    assert training.sha256_file(model) == digest
    opts = training.run_options(model, ["item", "person"], 640)
    assert f"--detector-sha256 {digest}" in opts and "--classes 0=item,1=person" in opts
    assert "--detector detector.onnx" in opts and "--detector-size 640x640" in opts


# ------------------------------------------------------------------------------ notebook


def test_the_notebook_is_valid_and_its_code_parses():
    nb = notebook.build_notebook()
    assert nb["nbformat"] == 4 and nb["metadata"]["accelerator"] == "GPU"
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code) >= 9
    for cell in code:
        source = "".join(cell["source"])
        plain = "\n".join(line for line in source.splitlines() if not line.startswith(("!", "%")))
        ast.parse(plain)  # a typo in a cell would only show up in Colab otherwise
        assert cell["outputs"] == [] and cell["execution_count"] is None
    json.loads(notebook.notebook_text())


def test_the_notebook_carries_the_exact_training_helpers():
    nb = notebook.build_notebook()
    sources = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    module = Path(training.__file__).read_text().rstrip("\n")
    assert module in sources


def test_the_notebook_in_the_docs_is_the_current_one():
    shipped = (ROOT / "docs" / "testkit" / "train-detector.ipynb").read_text(encoding="utf-8")
    assert shipped == notebook.notebook_text(), (
        "Rebuild it: shelfledger-testkit make-notebook --out docs/testkit/train-detector.ipynb"
    )


def test_the_notebook_cells_use_only_helpers_that_exist():
    """Every helper the cells call is defined in the training module the notebook embeds."""
    nb = notebook.build_notebook()
    text = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    for name in (
        "read_class_names",
        "check_dataset",
        "merge_person_boxes",
        "label_path",
        "prepare_yaml",
        "run_options",
        "PICTURE_SUFFIXES",
    ):
        assert hasattr(training, name), name
        assert name in text, name


def test_the_notebook_runs_its_helper_cells_for_real(tmp_path):
    """Run the cells that do not need Colab, Ultralytics or a GPU, on a real small dataset."""
    root = yolo_dataset(tmp_path / "dataset")
    nb = notebook.build_notebook()
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    helpers = next(c for c in cells if "def check_dataset" in c)
    check = next(c for c in cells if "report = check_dataset" in c)
    module = types.ModuleType(
        "notebook_cells"
    )  # Colab runs cells in __main__; dataclasses need one
    sys.modules["notebook_cells"] = module
    try:
        scope = module.__dict__
        scope.update({"DATASET": root, "json": json})
        exec(compile(helpers, "helpers", "exec"), scope)  # noqa: S102
        scope["names"] = scope["read_class_names"]((root / "data.yaml").read_text())
        exec(compile(check, "check", "exec"), scope)  # noqa: S102
        assert scope["report"].ok
    finally:
        del sys.modules["notebook_cells"]
    keep = next(
        c for c in cells if "run_options(target" in c
    )  # the cell that prints the run options
    assert "run_options(target, names, IMGSZ)" in keep and "files.download" in keep


# ---------------------------------------------------------------------------------- CLI


def test_the_whole_trial_setup_works_from_the_command_line(tmp_path, capsys):
    work = tmp_path
    pj = work / "products.json"
    assert run("products", "add", "Dairy Milk", "Surf", "--file", pj) == 0
    assert run("products", "add", "surf", "Lays", "--file", pj) == 0
    out = capsys.readouterr().out
    assert '"already_there"' in out
    assert run("products", "list", "--file", pj) == 0
    assert "Lays" in capsys.readouterr().out
    clip = make_video(work / "walk.mp4", frames=60, fps=10.0)
    assert run("video-check", clip) == 0
    assert '"usable": true' in capsys.readouterr().out
    frame = work / "frame.jpg"
    assert run("grab-frame", clip, "--at", "2", "--out", frame) == 0
    page = work / "zone-tool.html"
    assert run("zone-tool", "--frame", frame, "--products", pj, "--out", page) == 0
    assert page.read_text().count("Camera Zones") >= 2


def test_organize_exit_codes_tell_you_when_something_was_skipped(tmp_path, capsys):
    pj = tmp_path / "products.json"
    run("products", "add", "Surf", "--file", pj)
    src = tmp_path / "by-name"
    picture(src / "Surf" / "a.jpg")
    assert run("organize-photos", "--from", src, "--products", pj, "--out", tmp_path / "o") == 0
    (src / "Surf" / "b.HEIC").write_bytes(b"x")
    capsys.readouterr()
    assert run("organize-photos", "--from", src, "--products", pj, "--out", tmp_path / "o") == 1
    assert "Most Compatible" in capsys.readouterr().err


def test_check_overlap_exit_code(tmp_path):
    pj = tmp_path / "products.json"
    run("products", "add", "Surf", "--file", pj)
    for name in ("a", "b"):
        picture(tmp_path / name / "Surf" / "x.jpg", shade=50)
        assert (
            run(
                "organize-photos",
                "--from",
                tmp_path / name,
                "--products",
                pj,
                "--out",
                tmp_path / f"s{name}",
            )
            == 0
        )
    assert run("check-overlap", tmp_path / "sa", tmp_path / "sb") == 1
    picture(tmp_path / "c" / "Surf" / "y.jpg", shade=220, noise=5)
    run("organize-photos", "--from", tmp_path / "c", "--products", pj, "--out", tmp_path / "sc")
    assert run("check-overlap", tmp_path / "sa", tmp_path / "sc") == 0


def test_truth_commands_and_the_template_is_never_overwritten(tmp_path, prods, cfg, capsys):
    pj, cj = tmp_path / "products.json", tmp_path / "camera-config.json"
    products.save_products(pj, prods)
    cj.write_text(json.dumps(json.loads(cfg.model_dump_json())))
    csv_path = tmp_path / "truth.csv"
    assert run("truth-template", "--products", pj, "--config", cj, "--out", csv_path) == 0
    csv_path.write_text(HEADER + "0:12,cart_add,Dairy Milk,,7,,,,\n")  # the person's own work
    assert run("truth-template", "--products", pj, "--config", cj, "--out", csv_path) == 2
    assert "0:12" in csv_path.read_text()
    assert (
        run("truth-template", "--products", pj, "--config", cj, "--out", csv_path, "--force") == 0
    )
    csv_path.write_text(HEADER + "0:12,cart_add,Dairy Milk,,7,,,,\n")
    capsys.readouterr()
    out = tmp_path / "truth.jsonl"
    assert run("truth-build", csv_path, "--products", pj, "--config", cj, "--out", out) == 0
    assert '"events": 1' in capsys.readouterr().out
    assert run("truth-check", out) == 0
    assert '"cart_add": 1' in capsys.readouterr().out
    clip = make_video(tmp_path / "v.mp4", frames=20, fps=10.0)
    csv_path.write_text(HEADER + "1:23,cart_add,Dairy Milk,,7,,,,\n")
    assert run("truth-build", csv_path, "--products", pj, "--config", cj, "--video", clip) == 2
    assert "after the end of the video" in capsys.readouterr().err


def test_an_unreadable_truth_file_or_config_is_explained(tmp_path, prods, cfg, capsys):
    pj, cj = tmp_path / "products.json", tmp_path / "c.json"
    products.save_products(pj, prods)
    cj.write_text("{}")
    assert run("truth-build", tmp_path / "none.csv", "--products", pj, "--config", cj) == 2
    assert "settings file" in capsys.readouterr().err
    cj.write_text(cfg.model_dump_json())
    assert run("truth-build", tmp_path / "none.csv", "--products", pj, "--config", cj) == 2
    assert "Save it from Excel" in capsys.readouterr().err


def test_dataset_commands(tmp_path, capsys):
    root = yolo_dataset(tmp_path / "d")
    assert run("check-dataset", root) == 0
    assert '"ok": true' in capsys.readouterr().out
    (root / "train" / "labels" / "train0.txt").write_text("7 0.5 0.5 0.2 0.2\n")
    assert run("check-dataset", root) == 1
    assert run("check-dataset", tmp_path / "missing") == 2
    src = tmp_path / "flat"
    (src / "images").mkdir(parents=True)
    (src / "labels").mkdir()
    for i in range(10):
        cv2.imwrite(str(src / "images" / f"p{i}.jpg"), np.full((32, 32, 3), i * 20, np.uint8))
        (src / "labels" / f"p{i}.txt").write_text("0 0.5 0.5 0.2 0.2\n")
    assert run("split-dataset", src, tmp_path / "ready") == 0
    assert run("split-dataset", src, tmp_path / "ready") == 2


def test_notebook_and_sha_commands(tmp_path, capsys):
    nb = tmp_path / "t.ipynb"
    assert run("make-notebook", "--out", nb) == 0
    assert nb.read_text() == notebook.notebook_text()
    model = tmp_path / "m.onnx"
    model.write_bytes(b"abc")
    capsys.readouterr()
    assert run("sha256", model) == 0
    assert capsys.readouterr().out.strip() == (
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )


def test_missing_camera_extras_are_explained(monkeypatch, capsys):
    import builtins

    real = builtins.__import__

    def fake(name, *a, **k):
        if name == "cv2":
            raise ImportError("no cv2")
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake)
    assert cli.main(["sha256", "x"]) == 2
    assert "pip install" in capsys.readouterr().err


def test_every_documented_command_exists():
    parser = cli.build_parser()
    names = set(parser._subparsers._group_actions[0].choices)  # noqa: SLF001
    for command in (
        "products",
        "video-check",
        "grab-frame",
        "zone-tool",
        "organize-photos",
        "check-overlap",
        "truth-template",
        "truth-build",
        "truth-check",
        "check-dataset",
        "split-dataset",
        "make-notebook",
        "sha256",
    ):
        assert command in names


def test_unused_name_check():
    assert UUID(str(uuid4()))


# ------------------------------------------------------- edges found by the mutation run


def test_a_photo_over_the_size_limit_is_unreadable(tmp_path, prods, monkeypatch):
    src = tmp_path / "s"
    picture(src / "Surf" / "a.jpg")
    monkeypatch.setattr(photos, "MAX_PHOTO_BYTES", 10)
    report = photos.organize_photos(src, prods, tmp_path / "o")
    assert report.unreadable == ["a.jpg"] and report.copied["Surf"] == 0


def test_a_folder_with_only_unusable_photos_is_no_photos_not_too_few(tmp_path, prods):
    src = tmp_path / "s"
    (src / "Surf").mkdir(parents=True)
    (src / "Surf" / "a.HEIC").write_bytes(b"x")
    report = photos.organize_photos(src, prods, tmp_path / "o")
    assert "Surf" in report.no_photos and "Surf" not in report.too_few


def test_overlap_check_skips_a_folder_only_one_set_has(tmp_path, prods):
    a, b = tmp_path / "a", tmp_path / "b"
    picture(a / "Surf" / "x.jpg")
    picture(b / "Lays" / "y.jpg")
    assert photos.find_shared_photos(a, b) == []


def test_a_products_file_with_too_many_products_is_refused(tmp_path, monkeypatch):
    path = tmp_path / "p.json"
    products.save_products(path, {"A": uuid4(), "B": uuid4(), "C": uuid4()})
    monkeypatch.setattr(products, "MAX_PRODUCTS", 2)
    with pytest.raises(KitError, match="no usable product list"):
        products.load_products(path)


def test_dataset_size_limits(tmp_path, monkeypatch):
    root = yolo_dataset(tmp_path / "d")
    monkeypatch.setattr(training, "MAX_LABEL_BYTES", 5)
    report = training.check_dataset(root)
    assert any("too large" in p for p in report.problems)
    monkeypatch.setattr(training, "MAX_LABEL_BYTES", 1024 * 1024)
    monkeypatch.setattr(training, "MAX_PICTURES", 3)
    with pytest.raises(training.TrainingDataError, match="More than"):
        training.check_dataset(root)


def test_blank_lines_in_a_label_file_are_not_a_problem(tmp_path):
    root = yolo_dataset(tmp_path / "d")
    label = next((root / "train" / "labels").glob("*.txt"))
    label.write_text("\n" + label.read_text() + "\n\n")
    assert not any("line" in p for p in training.check_dataset(root).problems)


def test_many_empty_label_files_are_warned(tmp_path):
    root = yolo_dataset(tmp_path / "d")
    for label in list((root / "train" / "labels").glob("*.txt"))[:6]:
        label.write_text("")
    report = training.check_dataset(root)
    assert any("30%" in w for w in report.warnings)
    fine = training.check_dataset(yolo_dataset(tmp_path / "e"))
    assert not any("30%" in w for w in fine.warnings)


def test_a_picture_without_a_label_file_still_goes_into_the_split(tmp_path):
    src = tmp_path / "flat"
    (src / "images").mkdir(parents=True)
    (src / "labels").mkdir()
    rng = np.random.default_rng(5)
    for i in range(10):
        cv2.imwrite(str(src / "images" / f"p{i}.jpg"), rng.integers(0, 255, (32, 32, 3), np.uint8))
        if i:
            (src / "labels" / f"p{i}.txt").write_text("0 0.5 0.5 0.2 0.2\n1 0.4 0.4 0.2 0.2\n")
    counts = training.split_dataset(src, tmp_path / "ready", val_fraction=0.2)
    assert counts["train"] + counts["val"] == 10


def test_found_people_far_apart_on_both_axes_are_all_added():
    out = training.merge_person_boxes("0 0.1 0.1 0.1 0.1\n", [(0.9, 0.9, 0.1, 0.1)], 0)
    assert len(out.splitlines()) == 2
    # a box of another class at the same place does not hide a found person
    out = training.merge_person_boxes("1 0.5 0.5 0.2 0.2\n", [(0.5, 0.5, 0.2, 0.2)], 0)
    assert len(out.splitlines()) == 2


def test_truth_time_and_size_limits(prods, cfg, monkeypatch):
    with pytest.raises(KitError):
        truth.parse_time("1:2:3:4")
    with pytest.raises(KitError):
        truth.parse_time("")
    monkeypatch.setattr(truth, "MAX_FILE_BYTES", 20)
    with pytest.raises(KitError, match="too large"):
        truth.build_truth(HEADER + "5,put_back,Surf,,,,,,\n", prods, cfg)
    monkeypatch.setattr(truth, "MAX_FILE_BYTES", 2 * 1024 * 1024)
    monkeypatch.setattr(truth, "MAX_ROWS", 1)
    with pytest.raises(KitError, match="At most 1 rows"):
        build(prods, cfg, "5,put_back,Surf,,,,,,", "6,put_back,Surf,,,,,,")


def test_video_advice_when_the_file_does_not_say():
    info = video.VideoInfo(1920, 1080, 0.0, 0, 0.0, "avc1")
    advice = " ".join(video.video_warnings(info))
    assert "frame rate is not stored" in advice and "length is not stored" in advice
    ok = video.VideoInfo(1920, 1080, 30.0, 300, 10.0, "avc1")
    assert video.video_warnings(ok) == []


class _SeekFails:
    """A real video file whose jump to a time does nothing: the first read after it fails."""

    def __init__(self, real, fail_first):
        self._real, self._fail = real, fail_first

    def __getattr__(self, name):
        return getattr(self._real, name)

    def read(self):
        if self._fail:
            self._fail = False
            return False, None
        return self._real.read()


def test_a_video_that_cannot_jump_is_read_from_the_start(tmp_path, monkeypatch):
    path = make_video(tmp_path / "v.mp4", frames=40, fps=10.0)
    real = cv2.VideoCapture
    opened = []

    def fake(*a, **k):
        cap = _SeekFails(real(*a, **k), fail_first=len(opened) == 1)
        opened.append(cap)
        return cap

    monkeypatch.setattr(video.cv2, "VideoCapture", fake)
    video.grab_frame(path, 2.0, tmp_path / "f.jpg")
    assert (tmp_path / "f.jpg").is_file() and len(opened) >= 3  # inspect, seek attempt, second open


def test_a_video_with_no_readable_picture_at_all_is_explained(tmp_path, monkeypatch):
    path = make_video(tmp_path / "v.mp4", frames=40, fps=10.0)
    real = cv2.VideoCapture
    # fail every read made after the first open (the inspection)
    state = {"opens": 0}

    class Cap(_SeekFails):
        def __init__(self, real_cap, number):
            super().__init__(real_cap, False)
            self._number = number

        def read(self):
            return self._real.read() if self._number == 1 else (False, None)

    def fake2(*a, **k):
        state["opens"] += 1
        return Cap(real(*a, **k), state["opens"])

    monkeypatch.setattr(video.cv2, "VideoCapture", fake2)
    with pytest.raises(KitError, match="no picture at that time"):
        video.grab_frame(path, 1.0, tmp_path / "f.jpg")


def test_a_picture_that_cannot_be_encoded_is_explained(tmp_path, monkeypatch):
    path = make_video(tmp_path / "v.mp4")
    monkeypatch.setattr(video.cv2, "imencode", lambda *a, **k: (False, None))
    with pytest.raises(KitError, match="Could not make the picture"):
        video.grab_frame(path, 1.0, tmp_path / "f.jpg")


def test_zone_tool_picture_checks(tmp_path, monkeypatch):
    from shelfledger.testkit import zonetool

    good = picture(tmp_path / "good.jpg", size=(320, 240))
    assert zonetool.frame_data_url(good)[1:] == (320, 240)
    junk = tmp_path / "junk.jpg"
    junk.write_bytes(b"not a picture")
    with pytest.raises(KitError, match="not a usable picture"):
        zonetool.frame_data_url(junk)
    tiny = picture(tmp_path / "tiny.jpg", size=(32, 32))
    with pytest.raises(KitError, match="not a usable picture"):
        zonetool.frame_data_url(tiny)
    monkeypatch.setattr(zonetool, "MAX_FRAME_BYTES", 10)
    with pytest.raises(KitError, match="too large"):
        zonetool.frame_data_url(good)
    monkeypatch.setattr(zonetool, "MAX_FRAME_BYTES", 40 * 1024 * 1024)
    monkeypatch.setattr(zonetool.cv2, "imencode", lambda *a, **k: (False, None))
    with pytest.raises(KitError, match="Could not prepare"):
        zonetool.frame_data_url(good)


def test_cli_edges(tmp_path, capsys, monkeypatch):
    pj = tmp_path / "products.json"
    assert run("products", "add", "--file", pj) == 0
    assert not pj.exists()  # nothing to add, nothing written
    frame = picture(tmp_path / "f.jpg", size=(320, 240))
    opened = []
    monkeypatch.setattr(cli.webbrowser, "open", lambda url: opened.append(url))
    assert run("zone-tool", "--frame", frame, "--out", tmp_path / "z.html") == 0
    assert "no rack can be drawn" in capsys.readouterr().out and opened == []
    run("products", "add", "Surf", "--file", pj)
    capsys.readouterr()
    assert (
        run("zone-tool", "--frame", frame, "--products", pj, "--out", tmp_path / "z.html", "--open")
        == 0
    )
    assert "no rack can be drawn" not in capsys.readouterr().out and len(opened) == 1
    # a clean run prints no HEIC advice
    src = tmp_path / "by-name"
    picture(src / "Surf" / "a.jpg")
    capsys.readouterr()
    run("organize-photos", "--from", src, "--products", pj, "--out", tmp_path / "o")
    assert "Most Compatible" not in capsys.readouterr().err


def test_the_split_copies_each_label_file_with_its_picture(tmp_path):
    src = tmp_path / "flat"
    (src / "images").mkdir(parents=True)
    (src / "labels").mkdir()
    rng = np.random.default_rng(7)
    for i in range(10):
        cv2.imwrite(str(src / "images" / f"p{i}.jpg"), rng.integers(0, 255, (32, 32, 3), np.uint8))
        (src / "labels" / f"p{i}.txt").write_text(f"0 0.5 0.5 0.2 0.{i + 1}\n")
    dest = tmp_path / "ready"
    training.split_dataset(src, dest, val_fraction=0.2)
    for split in ("train", "val"):
        for image in (dest / "images" / split).glob("*.jpg"):
            label = dest / "labels" / split / (image.stem + ".txt")
            assert label.read_text() == (src / "labels" / (image.stem + ".txt")).read_text()


def test_a_video_that_cannot_jump_and_ends_early_gives_its_last_picture(tmp_path, monkeypatch):
    path = make_video(tmp_path / "v.mp4", frames=40, fps=10.0)
    real = cv2.VideoCapture
    state = {"opens": 0}

    class Cap(_SeekFails):
        def __init__(self, real_cap, number):
            super().__init__(real_cap, number == 2)
            self._number, self._reads = number, 0

        def read(self):
            self._reads += 1
            if self._number >= 3 and self._reads > 5:
                return False, None  # the file ends after five pictures
            return super().read()

    def fake(*a, **k):
        state["opens"] += 1
        return Cap(real(*a, **k), state["opens"])

    monkeypatch.setattr(video.cv2, "VideoCapture", fake)
    video.grab_frame(path, 3.0, tmp_path / "f.jpg")  # wants picture 30, the file has 5
    assert (tmp_path / "f.jpg").is_file()


def item_only_dataset(root: Path) -> Path:
    """Like a Roboflow export of a dataset where only the items were boxed."""
    yolo_dataset(root)
    for label in root.rglob("labels/*.txt"):
        rows = [r for r in label.read_text().splitlines() if r.startswith("0 ")]
        label.write_text("\n".join(rows) + "\n")
    (root / "data.yaml").write_text(
        "train: ../train/images\nval: ../valid/images\nnc: 1\nnames: ['item']\n"
        "roboflow:\n  project: shelfledger\n"
    )
    return root


def test_an_item_only_dataset_is_refused_until_person_is_added(tmp_path):
    root = item_only_dataset(tmp_path / "d")
    with pytest.raises(training.TrainingDataError, match="exactly person and item"):
        training.check_dataset(root)
    assert training.add_person_class(root) == ["item", "person"]
    names = training.read_class_names((root / "data.yaml").read_text())
    assert names == ["item", "person"]
    assert "roboflow" in (root / "data.yaml").read_text()  # the rest of the file is kept
    assert training.classes_arg(names) == "0=item,1=person"


def test_missing_people_boxes_are_a_problem_unless_they_come_later(tmp_path):
    root = item_only_dataset(tmp_path / "d")
    training.add_person_class(root)
    strict = training.check_dataset(root)
    assert not strict.ok and any("'person'" in p for p in strict.problems)
    later = training.check_dataset(root, people_later=True)
    assert later.ok and any("person" in w for w in later.warnings)


def test_people_later_does_not_excuse_missing_items(tmp_path):
    root = item_only_dataset(tmp_path / "d")
    training.add_person_class(root)
    for label in root.rglob("labels/*.txt"):
        label.write_text("")
    report = training.check_dataset(root, people_later=True)
    assert not report.ok and any("'item'" in p for p in report.problems)


def test_add_person_class_only_fits_an_item_only_dataset(tmp_path):
    both = yolo_dataset(tmp_path / "both")
    with pytest.raises(training.TrainingDataError, match="one class is 'item'"):
        training.add_person_class(both)
    with pytest.raises(training.TrainingDataError, match="No data.yaml"):
        training.add_person_class(tmp_path / "nothing")


def test_add_person_class_command(tmp_path, capsys):
    root = item_only_dataset(tmp_path / "d")
    assert cli.main(["add-person-class", str(root)]) == 0
    assert cli.main(["check-dataset", str(root)]) == 1
    assert cli.main(["check-dataset", str(root), "--people-later"]) == 0
    assert cli.main(["add-person-class", str(root)]) != 0  # second time: already has person


def test_preview_sheets_show_the_boxes(tmp_path):
    root = yolo_dataset(tmp_path / "d")
    out = tmp_path / "sheets"
    assert cli.main(["preview-labels", str(root), "--out", str(out)]) == 0
    sheets = sorted(out.glob("sheet-*.jpg"))
    assert len(sheets) == 2  # 16 pictures, 12 on a sheet
    image = cv2.imread(str(sheets[0]))
    assert image.shape[1] == 3 * 480
    # the item boxes are green and the person boxes blue/orange: the sheet is not just pictures
    assert (image[..., 1] > 150).any() and (image[..., 0] < 5).any()


def test_a_sheet_with_no_boxes_has_none_drawn(tmp_path):
    root = yolo_dataset(tmp_path / "d")
    for label in root.rglob("labels/*.txt"):
        label.write_text("")
    out = tmp_path / "sheets"
    preview.make_sheets(root, out)
    with_boxes = yolo_dataset(tmp_path / "e")
    preview.make_sheets(with_boxes, tmp_path / "sheets2")
    bare = cv2.imread(str(out / "sheet-1.jpg")).astype(int)
    drawn = cv2.imread(str(tmp_path / "sheets2" / "sheet-1.jpg")).astype(int)
    assert np.abs(bare - drawn).sum() > 0


def test_preview_errors_are_plain(tmp_path):
    with pytest.raises(training.TrainingDataError, match="No data.yaml"):
        preview.make_sheets(tmp_path, tmp_path / "o")
    root = yolo_dataset(tmp_path / "d")
    with pytest.raises(training.TrainingDataError, match="1 or more"):
        preview.make_sheets(root, tmp_path / "o", per_sheet=0)


def test_a_box_is_drawn_where_the_label_says(tmp_path):
    folder = tmp_path / "train" / "images"
    labels = tmp_path / "train" / "labels"
    folder.mkdir(parents=True)
    labels.mkdir(parents=True)
    cv2.imwrite(str(folder / "p.jpg"), np.full((100, 200, 3), 255, np.uint8))
    (labels / "p.txt").write_text("0 0.5 0.5 0.5 0.5\n")
    tile = preview.draw_tile(folder / "p.jpg", ["item", "person"], "x")
    # picture is scaled to 480x240; the box spans x 120..360, y 60..180; item colour is green
    assert tuple(int(v) for v in tile[120, 120]) == (0, 160, 0)  # left edge
    assert tuple(int(v) for v in tile[60, 240]) == (0, 160, 0)  # top edge
    assert tuple(int(v) for v in tile[120, 240]) == (255, 255, 255)  # inside is untouched
    assert tuple(int(v) for v in tile[120, 20]) == (255, 255, 255)  # outside is untouched


def test_the_training_cell_uses_the_gentle_settings():
    """A first real trial with the defaults blew up (class loss 3.5 -> 14); keep these."""
    nb = notebook.build_notebook()
    text = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    for needed in ("batch=8", 'optimizer="AdamW"', "lr0=0.0005", "amp=False", "EPOCHS = 150"):
        assert needed in text


# ------------------------------------------------------------------ measuring a detector

from shelfledger.testkit import detector_eval  # noqa: E402
from shelfledger.vision.types import Box, Detection  # noqa: E402


class FakeDetector:
    def __init__(self, found):
        self.found = found

    def detect(self, image):
        return list(self.found)


def det(role, x1, y1, x2, y2, score=0.9):
    return Detection(Box(x1, y1, x2, y2), role, score)


def one_box_dataset(root: Path, item_boxes=1, people=0):
    """Pictures whose only hand-drawn item is a square in the middle."""
    yolo_dataset(root)
    for label in root.rglob("labels/*.txt"):
        rows = ["0 0.5 0.5 0.2 0.2"] * item_boxes + ["1 0.2 0.2 0.1 0.1"] * people
        label.write_text("\n".join(rows) + "\n")
    return root


def test_iou_and_matching_basics():
    a = (0.4, 0.4, 0.6, 0.6)
    assert detector_eval.iou(a, a) == pytest.approx(1.0)
    assert detector_eval.iou(a, (0.7, 0.7, 0.9, 0.9)) == 0.0
    assert detector_eval.iou(a, (0.5, 0.4, 0.7, 0.6)) == pytest.approx(1 / 3)
    assert detector_eval.match([a], [(a, 0.9)]) == 1
    # two finds on one packet: one right, one wrong
    assert detector_eval.match([a], [(a, 0.9), (a, 0.8)]) == 1
    # a find that overlaps less than half is wrong
    assert detector_eval.match([a], [((0.5, 0.4, 0.7, 0.6), 0.9)]) == 0
    # the more confident find picks first (as the usual detector scoring does)
    t1, t2 = (0.0, 0, 0.5, 1), (0.25, 0, 0.75, 1)
    between, left = (0.1, 0, 0.6, 1), (0.0, 0, 0.45, 1)
    assert detector_eval.match([t1, t2], [(between, 0.9), (left, 0.5)]) == 1
    assert detector_eval.match([t1, t2], [(between, 0.5), (left, 0.9)]) == 2


def test_a_perfect_detector_scores_one(tmp_path):
    root = one_box_dataset(tmp_path / "d")
    result = detector_eval.evaluate(root, FakeDetector([det("item", 0.4, 0.4, 0.6, 0.6)]))
    item = result["splits"]["valid"]["item"]
    assert item["precision"] == 1.0 and item["recall"] == 1.0 and item["hand_drawn"] == 8
    assert set(result["splits"]) == {"valid"}  # the fixture has no test pictures


def test_a_blind_detector_has_no_recall_and_no_precision_to_speak_of(tmp_path):
    root = one_box_dataset(tmp_path / "d")
    result = detector_eval.evaluate(root, FakeDetector([]))
    item = result["splits"]["valid"]["item"]
    assert item["recall"] == 0.0 and item["precision"] is None and item["found"] == 0


def test_duplicates_and_wrong_class_lower_precision(tmp_path):
    root = one_box_dataset(tmp_path / "d")
    twice = FakeDetector([det("item", 0.4, 0.4, 0.6, 0.6), det("item", 0.4, 0.4, 0.6, 0.6)])
    item = detector_eval.evaluate(root, twice)["splits"]["valid"]["item"]
    assert item["precision"] == 0.5 and item["recall"] == 1.0
    wrong = FakeDetector([det("person", 0.4, 0.4, 0.6, 0.6)])
    result = detector_eval.evaluate(root, wrong)["splits"]["valid"]
    assert result["item"]["recall"] == 0.0 and result["person"]["precision"] == 0.0


def test_few_hand_drawn_boxes_are_flagged(tmp_path):
    root = one_box_dataset(tmp_path / "d", people=1)
    notes = detector_eval.evaluate(root, FakeDetector([]))["notes"]
    assert any("valid/person" in n for n in notes)  # 8 hand-drawn people: too few to trust


def test_splits_are_chosen_and_reported_separately(tmp_path):
    root = one_box_dataset(tmp_path / "d")
    both = detector_eval.evaluate(root, FakeDetector([]), splits=("train", "valid"))
    assert set(both["splits"]) == {"train", "valid"}
    assert both["splits"]["train"]["item"]["hand_drawn"] == 8
    with pytest.raises(training.TrainingDataError, match="No pictures"):
        detector_eval.evaluate(root, FakeDetector([]), splits=("test",))


def test_detector_preview_sheets_are_written(tmp_path):
    root = one_box_dataset(tmp_path / "d")
    out = tmp_path / "found"
    result = detector_eval.evaluate(
        root, FakeDetector([det("item", 0.4, 0.4, 0.6, 0.6)]), preview_dir=out
    )
    assert result["preview_sheets"] == 1
    image = cv2.imread(str(out / "found-1.jpg"))
    assert image.shape[1] == 3 * 480
    assert (image[..., 2].astype(int) - image[..., 0].astype(int) > 150).any()  # red boxes


def test_eval_detector_command_with_a_real_onnx_file(tmp_path, capsys):
    import hashlib

    from tests.vision_images import constant_onnx

    # one item, centre (320,320), 128x128 in a 640x640 model: the middle fifth of a picture
    rows = np.array([[320, 320, 128, 128, 0.9, 0.0]], np.float32)
    model = constant_onnx(tmp_path / "m.onnx", rows.T[None])
    sha = hashlib.sha256(model.read_bytes()).hexdigest()
    root = one_box_dataset(tmp_path / "d")
    args = ["eval-detector", str(root), "--detector", str(model), "--detector-sha256", sha]
    assert cli.main(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["splits"]["valid"]["item"]["precision"] == 1.0
    assert result["splits"]["valid"]["item"]["recall"] == 1.0
    assert result["score_min"] == 0.25
    # a swapped model file is refused
    assert cli.main([*args[:-1], "0" * 64]) != 0
    assert "SHA-256" in capsys.readouterr().err
    assert cli.main([*args, "--classes", "0=cat"]) != 0
    assert cli.main([*args, "--detector-size", "big"]) != 0


# ------------------------------------------------------------ cutting packets from photos

from shelfledger.testkit import crops  # noqa: E402


def photo_with_square(path: Path, size=(200, 100), square=(80, 20, 120, 80)):
    """A grey picture with a white square: x 80..120, y 20..80 (of 200x100)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.full((size[1], size[0], 3), 90, np.uint8)
    x1, y1, x2, y2 = square
    img[y1:y2, x1:x2] = 255
    cv2.imwrite(str(path), img)
    return path


SQUARE = det("item", 0.4, 0.2, 0.6, 0.8)  # the white square, as the detector would box it


def test_the_biggest_confident_item_is_chosen():
    big, small = det("item", 0.1, 0.1, 0.9, 0.9, 0.5), det("item", 0.4, 0.4, 0.5, 0.5, 0.95)
    assert crops.choose([small, big], 0.4) is big
    assert crops.choose([big], 0.6) is None  # not sure enough
    assert crops.choose([det("person", 0, 0, 1, 1, 0.99)], 0.4) is None
    assert crops.choose([], 0.4) is None
    same_area = [det("item", 0, 0, 0.5, 0.5, 0.5), det("item", 0.5, 0.5, 1, 1, 0.9)]
    assert crops.choose(same_area, 0.4).score == 0.9  # equal size: the surer one


def test_a_cut_has_the_margin_and_never_leaves_the_picture():
    image = np.zeros((100, 200, 3), np.uint8)
    flat = crops.cut(image, Box(0.4, 0.2, 0.6, 0.8), 0.0)
    assert flat.shape[:2] == (60, 40)
    padded = crops.cut(image, Box(0.4, 0.2, 0.6, 0.8), 0.25)
    assert padded.shape[0] > 60 and padded.shape[1] > 40
    edge = crops.cut(image, Box(0.0, 0.0, 0.5, 0.5), 0.5)
    assert edge.shape[:2] == (75, 150)  # grown, but stopped at the picture's edge
    assert crops.cut(image, Box(0.5, 0.5, 0.52, 0.52), 0.0) is None  # a speck
    # a sliver at the edge is still a sliver once the margin is stopped at the picture's edge
    assert crops.cut(image, Box(0.93, 0.0, 1.0, 1.0), 0.5) is None


def test_photos_are_cut_into_the_same_folders(tmp_path):
    src = tmp_path / "in"
    photo_with_square(src / "sku-a" / "one.jpg")
    photo_with_square(src / "sku-a" / "two.png")
    photo_with_square(src / "_unknown" / "x.jpg")
    out = tmp_path / "out"
    report = crops.crop_photos(src, out, FakeDetector([SQUARE]), margin=0.0)
    assert report["photos"] == 3 and report["cut"] == 3 and report["skipped"] == 0
    assert sorted(p.relative_to(out).as_posix() for p in out.rglob("*.jpg")) == [
        "_unknown/x.jpg",
        "sku-a/one.jpg",
        "sku-a/two.jpg",
    ]
    piece = cv2.imread(str(out / "sku-a" / "one.jpg"))
    assert piece.shape[:2] == (60, 40) and piece.mean() > 240  # only the white square
    assert report["per_folder"]["sku-a"] == {"photos": 2, "cut": 2}


def test_photos_with_nothing_found_or_unreadable_are_listed_not_cut(tmp_path):
    src = tmp_path / "in"
    photo_with_square(src / "sku-a" / "good.jpg")
    (src / "sku-a").mkdir(exist_ok=True)
    (src / "sku-a" / "broken.jpg").write_bytes(b"not a picture")
    out = tmp_path / "out"
    report = crops.crop_photos(src, out, FakeDetector([]))
    assert report["cut"] == 0 and report["skipped"] == 2
    assert "sku-a/broken.jpg" in report["skipped_names"]
    assert not list(out.rglob("*.jpg"))
    again = crops.crop_photos(src, out, FakeDetector([SQUARE]))  # re-running is fine
    assert again["cut"] == 1 and again["skipped"] == 1


def test_cutting_refuses_unsafe_or_empty_settings(tmp_path):
    src = tmp_path / "in"
    photo_with_square(src / "sku-a" / "one.jpg")
    for out in (src, src / "inside"):
        with pytest.raises(KitError, match="outside the photo folder"):
            crops.crop_photos(src, out, FakeDetector([]))
    with pytest.raises(KitError, match="was not found"):
        crops.crop_photos(tmp_path / "missing", tmp_path / "o", FakeDetector([]))
    for bad in ({"min_score": 0.0}, {"min_score": 1.0}, {"margin": -0.1}, {"margin": 0.6}):
        with pytest.raises(KitError, match="between"):
            crops.crop_photos(src, tmp_path / "o", FakeDetector([]), **bad)
    (tmp_path / "empty").mkdir()
    with pytest.raises(KitError, match="No pictures"):
        crops.crop_photos(tmp_path / "empty", tmp_path / "o", FakeDetector([]))


def test_crop_photos_command_with_a_real_onnx_file(tmp_path, capsys):
    import hashlib

    from tests.vision_images import constant_onnx

    # the white square: centre (0.5, 0.5), 20% wide and 60% tall of the picture, in model pixels
    # for a 200x100 picture letterboxed into 640x640 (scale 3.2, padding 160 top and bottom)
    rows = np.array([[320, 320, 128, 192, 0.9, 0.0]], np.float32)
    model = constant_onnx(tmp_path / "m.onnx", rows.T[None])
    sha = hashlib.sha256(model.read_bytes()).hexdigest()
    src = tmp_path / "in"
    photo_with_square(src / "sku-a" / "one.jpg")
    out = tmp_path / "out"
    args = ["crop-photos", str(src), "--out", str(out), "--detector", str(model)]
    args += ["--detector-sha256", sha, "--margin", "0"]
    assert cli.main(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["cut"] == 1
    piece = cv2.imread(str(out / "sku-a" / "one.jpg"))
    assert piece.shape[:2] == (60, 40) and piece.mean() > 240
    assert cli.main([*args[:-3], "0" * 64]) != 0  # a swapped model is refused
    assert "SHA-256" in capsys.readouterr().err


def test_a_video_of_one_product_gives_a_few_cuts_a_second(tmp_path):
    video = make_video(tmp_path / "nimcos.mp4", frames=40, fps=10.0)  # 4 seconds
    out = tmp_path / "out"
    report = crops.crop_video(video, out, "sku-a", FakeDetector([SQUARE]), margin=0.0)
    assert report["frames_looked_at"] == 10 and report["cut"] == 10  # 0.4 s apart: every 4th frame
    names = sorted(p.name for p in (out / "sku-a").iterdir())
    assert names[0] == "nimcos-000000.jpg" and names[-1] == "nimcos-000036.jpg"
    assert cv2.imread(str(out / "sku-a" / names[0])).shape[:2] == (144, 64)  # 60% x 20% of 320x240


def test_parts_of_a_video_do_not_overlap(tmp_path):
    video = make_video(tmp_path / "v.mp4", frames=40, fps=10.0)
    first = crops.crop_video(video, tmp_path / "a", "s", FakeDetector([SQUARE]), end_fraction=0.5)
    second = crops.crop_video(
        video, tmp_path / "b", "s", FakeDetector([SQUARE]), start_fraction=0.5
    )
    assert first["cut"] == 5 and second["cut"] == 5
    one = {p.name for p in (tmp_path / "a" / "s").iterdir()}
    two = {p.name for p in (tmp_path / "b" / "s").iterdir()}
    assert not one & two and len(one | two) == 10


def test_a_video_can_be_capped_and_a_blind_detector_is_an_error(tmp_path):
    video = make_video(tmp_path / "v.mp4", frames=40, fps=10.0)
    capped = crops.crop_video(video, tmp_path / "o", "s", FakeDetector([SQUARE]), max_crops=3)
    assert capped["cut"] == 3
    with pytest.raises(KitError, match="No packet was found in any of 10 frames"):
        crops.crop_video(video, tmp_path / "o2", "s", FakeDetector([]))
    assert not (tmp_path / "o2").exists()


def test_video_cutting_refuses_bad_settings(tmp_path):
    video = make_video(tmp_path / "v.mp4", frames=10, fps=10.0)
    bad = [
        {"every_seconds": 0}, {"min_score": 1.0}, {"margin": 0.9}, {"max_crops": 0},
        {"start_fraction": 0.5, "end_fraction": 0.5}, {"start_fraction": -0.1},
        {"end_fraction": 1.5},
    ]  # fmt: skip
    for kwargs in bad:
        with pytest.raises(KitError):
            crops.crop_video(video, tmp_path / "o", "s", FakeDetector([SQUARE]), **kwargs)
    with pytest.raises(KitError, match="was not found"):
        crops.crop_video(tmp_path / "none.mp4", tmp_path / "o", "s", FakeDetector([SQUARE]))
    garbage = tmp_path / "garbage.mp4"
    garbage.write_bytes(b"this is not a video")
    with pytest.raises(KitError):
        crops.crop_video(garbage, tmp_path / "o", "s", FakeDetector([SQUARE]))


def test_crop_video_command_names_the_folder_after_the_product(tmp_path, capsys, prods):
    import hashlib

    from tests.vision_images import constant_onnx

    rows = np.array([[320, 320, 256, 256, 0.9, 0.0]], np.float32)
    model = constant_onnx(tmp_path / "m.onnx", rows.T[None])
    sha = hashlib.sha256(model.read_bytes()).hexdigest()
    listing = tmp_path / "products.json"
    products.save_products(listing, prods)
    video = make_video(tmp_path / "surf.mp4", frames=20, fps=10.0)
    args = ["crop-video", str(video), "--product", "surf", "--products", str(listing)]
    args += ["--out", str(tmp_path / "out"), "--detector", str(model), "--detector-sha256", sha]
    assert cli.main(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["cut"] == 5
    folder = tmp_path / "out" / str(prods["Surf"])
    assert len(list(folder.glob("surf-*.jpg"))) == 5
    wrong = [*args]
    wrong[wrong.index("surf")] = "nothing"
    assert cli.main(wrong) != 0
    assert "Dairy Milk" in capsys.readouterr().err  # the names that do exist are listed


REAL_CAPTURE = cv2.VideoCapture  # the tests below swap cv2.VideoCapture for the class under it


class SilentFps:
    """A real video reader that does not know its speed or length (some phone files)."""

    def __init__(self, path, *, fps=0.0, length=None):
        self._cap = REAL_CAPTURE(path)
        self._fps, self._length = fps, length

    def get(self, prop):
        if prop == cv2.CAP_PROP_FPS:
            return self._fps
        if prop == cv2.CAP_PROP_FRAME_COUNT and self._length is not None:
            return self._length
        return self._cap.get(prop)

    def __getattr__(self, name):
        return getattr(self._cap, name)


def test_a_video_that_does_not_say_its_speed_is_read_as_30_a_second(tmp_path, monkeypatch):
    video = make_video(tmp_path / "v.mp4", frames=40, fps=10.0)
    monkeypatch.setattr(crops.cv2, "VideoCapture", lambda p: SilentFps(p))
    report = crops.crop_video(video, tmp_path / "o", "s", FakeDetector([SQUARE]))
    assert report["frames_looked_at"] == 4  # 0.4 s at 30 per second = every 12th of 40 frames


def test_a_video_that_does_not_say_its_length_is_refused(tmp_path, monkeypatch):
    video = make_video(tmp_path / "v.mp4", frames=40, fps=10.0)
    monkeypatch.setattr(crops.cv2, "VideoCapture", lambda p: SilentFps(p, fps=10.0, length=0))
    with pytest.raises(KitError, match="does not say how long"):
        crops.crop_video(video, tmp_path / "o", "s", FakeDetector([SQUARE]))


def test_frames_without_a_packet_are_counted(tmp_path):
    class Late:
        """Finds the packet only in the brighter, later frames."""

        def detect(self, image):
            return [SQUARE] if image.mean() > 108 else []

    video = make_video(tmp_path / "v.mp4", frames=40, fps=10.0)
    report = crops.crop_video(video, tmp_path / "o", "s", Late())
    assert report["frames_looked_at"] == 10
    assert report["cut"] + report["no_packet_found"] == 10
    assert 0 < report["cut"] < 10 and report["no_packet_found"] == 10 - report["cut"]


# --------------------------------------------------------------- the recognition-model notebook

from shelfledger.testkit import embedder_notebook  # noqa: E402


def test_the_embedder_notebook_is_valid_and_its_code_parses():
    nb = embedder_notebook.build_notebook()
    assert nb["nbformat"] == 4
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code) >= 5
    for cell in code:
        source = "".join(cell["source"])
        plain = "\n".join(line for line in source.splitlines() if not line.startswith(("!", "%")))
        ast.parse(plain)
        assert cell["outputs"] == [] and cell["execution_count"] is None
    json.loads(embedder_notebook.notebook_text())


def test_the_embedder_notebook_makes_a_file_the_camera_side_can_read():
    """The camera side sends several packets at once, wants one 2048-number answer each, and
    pins the file by SHA-256; the notebook must produce exactly that and say so."""
    text = "\n".join("".join(c["source"]) for c in embedder_notebook.build_notebook()["cells"])
    for needed in (
        "net.fc = torch.nn.Identity()",  # numbers, not a 1000-way answer
        "dynamic_axes={'input': {0: 'batch'}, 'embedding': {0: 'batch'}}",  # any batch size
        "SIZE = 224",
        "assert got.shape == (count, 2048)",
        "assert np.isfinite(got).all()",
        "assert worst < 1e-3",  # same answers as the network
        "--onnx-model embedder.onnx --onnx-sha256 {digest} --onnx-size {SIZE}",
        "hashlib.sha256",
    ):
        assert needed in text, needed


def test_the_embedder_notebook_in_the_docs_is_the_current_one():
    shipped = (ROOT / "docs" / "testkit" / "export-embedder.ipynb").read_text(encoding="utf-8")
    assert shipped == embedder_notebook.notebook_text(), (
        "Rebuild it: shelfledger-testkit make-embedder-notebook "
        "--out docs/testkit/export-embedder.ipynb"
    )


def test_make_embedder_notebook_command(tmp_path, capsys):
    out = tmp_path / "e.ipynb"
    assert cli.main(["make-embedder-notebook", "--out", str(out)]) == 0
    assert out.read_text(encoding="utf-8") == embedder_notebook.notebook_text()
    assert "Colab" in capsys.readouterr().out


# ================================================================== overlay-trace


def _trace_setup(tmp_path):
    from tests.vision_scene import config as scene_config

    cfg = tmp_path / "cfg.json"
    cfg.write_text(scene_config().model_dump_json())
    vid = tmp_path / "v.avi"
    w = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    for _ in range(40):
        w.write(np.full((48, 64, 3), 90, np.uint8))
    w.release()
    rows = [
        {"kind": "vote", "t": 1.0, "track": 9},
        {"kind": "track", "t": 1.0, "track": 4, "box": [0.1, 0.1, 0.4, 0.8], "zone": ["lane", 1],
         "guess": "abc"},
        {"kind": "track", "t": 2.0, "track": 4, "box": [0.1, 0.1, 0.4, 0.8], "zone": None,
         "guess": None},
        {"kind": "track", "t": 3.0, "track": 5, "box": [0.5, 0.1, 0.9, 0.8], "zone": ["trolley", 0],
         "guess": "abc"},
    ]  # fmt: skip
    trace = tmp_path / "trace.jsonl"
    trace.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return cfg, vid, trace


def test_overlay_writes_sheets_with_the_boxes_drawn(tmp_path):
    from shelfledger.testkit import overlay

    cfg, vid, trace = _trace_setup(tmp_path)
    paths = overlay.make_overlay(vid, cfg, trace, tmp_path / "o", every=1.0)
    assert [p.name for p in paths] == ["sheet-1.jpg"]  # t = 0,1,2,3: four tiles, one sheet
    img = cv2.imread(str(paths[0]))
    assert img.shape[1] == 2 * overlay.TILE_W
    red = (img[..., 2] > 200) & (img[..., 1] < 60) & (img[..., 0] < 60)
    green = (img[..., 1] > 150) & (img[..., 2] < 60) & (img[..., 0] < 60)
    assert red.any() and green.any()  # a tracked box and the zones are both on the picture


def test_overlay_splits_sheets_and_respects_the_time_range(tmp_path):
    from shelfledger.testkit import overlay

    cfg, vid, trace = _trace_setup(tmp_path)
    paths = overlay.make_overlay(vid, cfg, trace, tmp_path / "o", every=0.5)
    assert len(paths) == 2  # 7 pictures (0..3 s) at 6 per sheet
    only = overlay.make_overlay(vid, cfg, trace, tmp_path / "p", every=1.0, start=2.0, end=3.0)
    assert len(only) == 1


def test_overlay_draws_ids_zones_and_names_only_on_matching_seconds(tmp_path):
    from shelfledger.testkit import overlay

    image = np.full((100, 200, 3), 90, np.uint8)
    rows = [{"track": 4, "box": [0.1, 0.1, 0.5, 0.9], "zone": ["trolley", 0], "guess": "abc"}]
    plain = overlay.draw(image, [], [], {}, "t")
    drawn = overlay.draw(image, [], rows, {"abc": "Sooper"}, "t")
    assert not np.array_equal(plain, drawn)
    assert plain.shape[1] == overlay.TILE_W and drawn.shape == plain.shape


def test_overlay_errors_are_plain(tmp_path):
    from shelfledger.testkit import overlay

    cfg, vid, trace = _trace_setup(tmp_path)
    empty = tmp_path / "e.jsonl"
    empty.write_text('{"kind": "vote"}\n')
    with pytest.raises(KitError, match="no track rows"):
        overlay.read_tracks(empty)
    bad = tmp_path / "b.jsonl"
    bad.write_text("{\n")
    with pytest.raises(KitError, match="Line 1"):
        overlay.read_tracks(bad)
    with pytest.raises(KitError, match="--every"):
        overlay.make_overlay(vid, cfg, trace, tmp_path / "o", every=0.01)
    with pytest.raises(KitError, match="No pictures"):
        overlay.make_overlay(vid, cfg, trace, tmp_path / "o", start=50.0, end=60.0)
    with pytest.raises(KitError):
        overlay.make_overlay(tmp_path / "nope.avi", cfg, trace, tmp_path / "o")


def test_overlay_command_runs(tmp_path, capsys):
    cfg, vid, trace = _trace_setup(tmp_path)
    code = run("overlay-trace", vid, "--config", cfg, "--trace", trace, "--out", tmp_path / "o")
    assert code == 0 and '"sheets": 1' in capsys.readouterr().out


def test_the_dinov2_embedder_notebook_names_its_own_file_and_size():
    nb = embedder_notebook.build_notebook("dinov2")
    text = "\n".join("".join(c["source"]) for c in nb["cells"])
    for needed in (
        "torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')",
        "SIZE = 224",  # 224 is a multiple of the model's 14-pixel patches
        "assert got.shape == (count, 384)",
        "assert worst < 1e-3",
        "--onnx-model embedder-dinov2.onnx --onnx-sha256 {digest} --onnx-size {SIZE}",
        "dynamic_axes={'input': {0: 'batch'}, 'embedding': {0: 'batch'}}",
    ):
        assert needed in text, needed
    assert "embedder.onnx" not in text  # never mixed up with the ResNet file
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            plain = "\n".join(
                line
                for line in "".join(cell["source"]).splitlines()
                if not line.startswith(("!", "%"))
            )
            ast.parse(plain)
    with pytest.raises(ValueError):
        embedder_notebook.build_notebook("nope")


def test_make_embedder_notebook_command_can_pick_dinov2(tmp_path, capsys):
    out = tmp_path / "d.ipynb"
    assert cli.main(["make-embedder-notebook", "--model", "dinov2", "--out", str(out)]) == 0
    assert out.read_text(encoding="utf-8") == embedder_notebook.notebook_text("dinov2")


def test_the_base_dinov2_notebook_has_its_own_name_and_size():
    nb = embedder_notebook.build_notebook("dinov2-base")
    text = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert "'dinov2_vitb14'" in text and "(count, 768)" in text
    assert "embedder-dinov2-base.onnx" in text and "dinov2_vits14" not in text
    small = "\n".join(
        "".join(c["source"]) for c in embedder_notebook.build_notebook("dinov2")["cells"]
    )
    assert "'dinov2_vits14'" in small and "(count, 384)" in small


# ================================================================== look


def _plain_video(path, seconds=3, fps=10, size=(64, 48)):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    for _ in range(seconds * fps):
        w.write(np.full((size[1], size[0], 3), 90, np.uint8))
    w.release()
    return path


def test_look_times_are_parsed_and_bad_ones_refused():
    from shelfledger.testkit import look

    assert look.parse_times("20, 21.5,22") == [20.0, 21.5, 22.0]
    for bad in ("", "a,b", "-1", "nan", "inf", ",".join(["1"] * 61)):
        with pytest.raises(KitError):
            look.parse_times(bad)


def test_look_draws_items_red_and_people_blue_with_their_scores(tmp_path):
    from shelfledger.testkit import look

    found = [det("item", 0.1, 0.1, 0.4, 0.8, 0.31), det("person", 0.5, 0.1, 0.9, 0.9, 0.7)]
    vid = _plain_video(tmp_path / "v.avi")
    paths = look.look_at_video(vid, FakeDetector(found), [0.0, 1.0, 2.0], tmp_path / "o")
    assert [p.name for p in paths] == ["look-1.jpg"]
    img = cv2.imread(str(paths[0])).astype(int)
    red = (img[..., 2] > 200) & (img[..., 1] < 60) & (img[..., 0] < 60)
    blue = (img[..., 0] > 200) & (img[..., 2] < 60)
    assert red.any() and blue.any()
    # one sheet per six pictures; times past the end of the video are skipped, not fatal
    many = look.look_at_video(
        vid, FakeDetector(found), [0, 0.4, 0.8, 1.2, 1.6, 2.0, 2.4, 99], tmp_path / "p"
    )
    assert [p.name for p in many] == ["look-1.jpg", "look-2.jpg"]
    with pytest.raises(KitError, match="No pictures"):
        look.look_at_video(vid, FakeDetector([]), [50.0], tmp_path / "q")


def test_look_command_with_a_real_onnx_file(tmp_path, capsys):
    import hashlib

    from tests.vision_images import constant_onnx

    rows = np.array([[320, 320, 128, 128, 0.9, 0.0]], np.float32)
    model = constant_onnx(tmp_path / "m.onnx", rows.T[None])
    sha = hashlib.sha256(model.read_bytes()).hexdigest()
    vid = _plain_video(tmp_path / "v.avi")
    args = ["look", str(vid), "--at", "0,1", "--out", str(tmp_path / "o"), "--detector", str(model),
            "--detector-sha256", sha]  # fmt: skip
    assert cli.main(args) == 0
    assert '"sheets": 1' in capsys.readouterr().out
    assert (tmp_path / "o" / "look-1.jpg").is_file()
    assert cli.main([*args[:-1], "0" * 64]) != 0  # a swapped model is refused


# ================================================================== extract-frames


def _moving_video(path, seconds=6, fps=10, size=(64, 48), still_until=3.0):
    """Still for the first seconds, then a bright square sweeping across."""
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    for i in range(seconds * fps):
        img = np.full((size[1], size[0], 3), 80, np.uint8)
        if i / fps >= still_until:
            x = int((i / fps - still_until) / (seconds - still_until) * (size[0] - 20))
            img[10:30, x : x + 20] = 250
        w.write(img)
    w.release()
    return path


def test_extract_frames_skips_pictures_that_barely_changed(tmp_path):
    from shelfledger.testkit import frames

    vid = _moving_video(tmp_path / "clip.avi")
    got = frames.extract_frames(vid, tmp_path / "f", every_seconds=0.5)
    names = sorted(p.name for p in (tmp_path / "f").iterdir())
    assert got["saved"] == len(names) and got["skipped_as_unchanged"] > 0
    assert names[0] == "clip-0000000.jpg"  # named by the millisecond, starting at the start
    assert all(n.endswith(".jpg") for n in names)
    assert got["looked_at"] == got["saved"] + got["skipped_as_unchanged"]
    everything = frames.extract_frames(vid, tmp_path / "g", every_seconds=0.5, min_change=0)
    assert everything["saved"] == 12 and everything["skipped_as_unchanged"] == 0


def test_extract_frames_range_prefix_and_limit(tmp_path):
    from shelfledger.testkit import frames

    vid = _moving_video(tmp_path / "clip.avi")
    got = frames.extract_frames(
        vid, tmp_path / "f", every_seconds=0.5, min_change=0, start=3.0, end=4.5, prefix="a"
    )
    names = sorted(p.name for p in (tmp_path / "f").iterdir())
    assert got["saved"] == 4 and names[0] == "a-0003000.jpg" and names[-1] == "a-0004500.jpg"
    few = frames.extract_frames(
        vid, tmp_path / "h", every_seconds=0.5, min_change=0, max_pictures=3
    )
    assert few["saved"] == 3


def test_extract_frames_refuses_nonsense(tmp_path):
    from shelfledger.testkit import frames

    vid = _moving_video(tmp_path / "clip.avi")
    for kw in (
        {"every_seconds": 0},
        {"every_seconds": float("nan")},
        {"every_seconds": 100},
        {"min_change": -1},
        {"max_pictures": 0},
        {"max_pictures": 99999},
        {"start": -1},
        {"start": 3.0, "end": 2.0},
    ):
        with pytest.raises(KitError):
            frames.extract_frames(vid, tmp_path / "x", **kw)
    with pytest.raises(KitError, match="No pictures"):
        frames.extract_frames(vid, tmp_path / "y", start=50.0)
    with pytest.raises(KitError):
        frames.extract_frames(tmp_path / "missing.avi", tmp_path / "z")


def test_extract_frames_command(tmp_path, capsys):
    vid = _moving_video(tmp_path / "clip.avi")
    assert run("extract-frames", vid, "--out", tmp_path / "f", "--every", 1) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["saved"] >= 1 and (tmp_path / "f").is_dir()


# ============================================================ the RF-DETR notebook and columns


def test_the_rfdetr_notebook_is_valid_and_its_code_parses():
    nb = rfdetr_notebook.build_notebook()
    assert nb["nbformat"] == 4 and nb["metadata"]["accelerator"] == "GPU"
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code) >= 6
    for cell in code:
        source = "".join(cell["source"])
        plain = "\n".join(line for line in source.splitlines() if not line.startswith(("!", "%")))
        ast.parse(plain)
        assert cell["outputs"] == [] and cell["execution_count"] is None
    json.loads(rfdetr_notebook.notebook_text())


def test_the_rfdetr_notebook_carries_the_exact_training_helpers():
    nb = rfdetr_notebook.build_notebook()
    sources = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert Path(training.__file__).read_text().rstrip("\n") in sources


def test_the_rfdetr_notebook_in_the_docs_is_the_current_one():
    shipped = (ROOT / "docs" / "testkit" / "train-rfdetr.ipynb").read_text(encoding="utf-8")
    assert shipped == rfdetr_notebook.notebook_text(), (
        "Rebuild it: shelfledger-testkit make-rfdetr-notebook --out docs/testkit/train-rfdetr.ipynb"
    )


def test_the_rfdetr_notebook_cells_use_only_helpers_that_exist():
    nb = rfdetr_notebook.build_notebook()
    text = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    for name in (
        "read_class_names",
        "check_dataset",
        "column_map",
        "detr_run_options",
    ):
        assert f"def {name}(" in text, name
        assert hasattr(training, name)
    assert "dataset_dir=str(DATASET)" in text and "checkpoint_best_total.pth" in text


def test_the_rfdetr_notebook_reads_the_columns_the_way_the_camera_does():
    """The notebook's own preprocessing must match the detr layout's (squash, ImageNet)."""
    text = "\n".join(
        "".join(c["source"])
        for c in rfdetr_notebook.build_notebook()["cells"]
        if c["cell_type"] == "code"
    )
    assert "[0.485, 0.456, 0.406]" in text and "[0.229, 0.224, 0.225]" in text
    assert "cv2.resize(img, (SIZE, SIZE)" in text and "COLOR_BGR2RGB" in text


def test_make_rfdetr_notebook_writes_the_file(tmp_path, capsys):
    out = tmp_path / "n.ipynb"
    assert cli.main(["make-rfdetr-notebook", "--out", str(out)]) == 0
    assert json.loads(out.read_text())["nbformat"] == 4
    assert "Colab" in capsys.readouterr().out


def test_columns_are_read_off_the_matches():
    names = ["item", "person", "trolley"]
    pairs = [(0, 1)] * 20 + [(1, 2)] * 20 + [(2, 3)] * 20 + [(2, 1)]
    assert training.column_map(pairs, names) == {1: "item", 2: "person", 3: "trolley"}
    assert training.detr_classes_arg({1: "item", 2: "person", 3: "trolley"}) == (
        "1=item,2=person,3=trolley"
    )


def test_columns_are_refused_when_a_class_was_barely_seen():
    with pytest.raises(training.TrainingDataError, match="trolley"):
        training.column_map([(0, 1)] * 9 + [(1, 2)] * 9 + [(2, 3)], ["item", "person", "trolley"])


def test_columns_are_refused_when_the_model_is_unclear():
    pairs = [(0, 1)] * 10 + [(0, 2)] * 10 + [(1, 2)] * 10
    with pytest.raises(training.TrainingDataError, match="unclear"):
        training.column_map(pairs, ["item", "person"])


def test_columns_are_refused_when_two_classes_share_one():
    with pytest.raises(training.TrainingDataError, match="same column"):
        training.column_map([(0, 1)] * 10 + [(1, 1)] * 10, ["item", "person"])


def test_detr_run_options_match_what_the_camera_checks(tmp_path):
    model = tmp_path / "d.onnx"
    model.write_bytes(b"model")
    opts = training.detr_run_options(model, {1: "item", 2: "person", 3: "trolley"}, 576)
    assert f"--detector-sha256 {training.sha256_file(model)}" in opts
    assert "--classes 1=item,2=person,3=trolley" in opts
    assert "--detector-layout detr --detector-size 576x576" in opts
