"""The YOLO26 detector kit, the Gemini embedder, the GPU option and the softer basket rule."""

import argparse
import json
import urllib.error
from pathlib import Path

import cv2
import numpy as np
import pytest

from shelfledger.testkit import yolo_notebook, yolo_training
from shelfledger.testkit.training import TrainingDataError
from shelfledger.vision import cli
from shelfledger.vision.embed import EmbedError, onnx_providers
from shelfledger.vision.gemini_embed import GeminiEmbedder, read_api_key, vector_of
from shelfledger.vision.types import Box
from tests.test_vision_products_auto import auto_stage, basket, zone_at
from tests.vision_images import constant_onnx

ROOT = Path(__file__).resolve().parents[1]
NAMES = ["nimcos-salty-sticks", "chocolatto", "sooper", "trolley", "person"]
KEY = "test-key-should-never-appear-anywhere"


# ------------------------------------------------------------------------------ the dataset


def make_dataset(root: Path, boxes: dict[str, list[str]]) -> Path:
    """boxes: split -> label lines for its one 640x480 picture."""
    for split, lines in boxes.items():
        (root / split / "images").mkdir(parents=True)
        (root / split / "labels").mkdir(parents=True)
        cv2.imwrite(str(root / split / "images" / "a.jpg"), np.full((480, 640, 3), 90, np.uint8))
        (root / split / "labels" / "a.txt").write_text("\n".join(lines) + "\n")
    return root


def test_every_product_becomes_item_and_the_rest_keep_their_meaning():
    assert yolo_training.class_map(NAMES) == {0: 0, 1: 0, 2: 0, 3: 1, 4: 2}
    assert yolo_training.class_map(["person", "sooper", "trolley"]) == {0: 2, 1: 0, 2: 1}


@pytest.mark.parametrize(
    "names",
    [["sooper", "person"], ["sooper", "trolley"], ["trolley", "person"], ["a", "a", "trolley"]],
)
def test_a_class_list_that_cannot_work_is_refused(names):
    with pytest.raises(TrainingDataError):
        yolo_training.class_map(names)


def test_the_merged_dataset_has_the_new_class_numbers(tmp_path):
    src = make_dataset(
        tmp_path / "src",
        {
            "train": ["0 0.5 0.5 0.2 0.2", "2 0.3 0.3 0.1 0.1", "3 0.6 0.6 0.3 0.3"],
            "valid": ["1 0.5 0.5 0.2 0.2", "4 0.4 0.4 0.2 0.5"],
        },
    )
    counts = yolo_training.merge_products_to_item(src, tmp_path / "out", NAMES)
    assert counts["train"] == {"pictures": 1, "item": 2, "trolley": 1, "person": 0}
    assert counts["valid"] == {"pictures": 1, "item": 1, "trolley": 0, "person": 1}
    train_lines = (tmp_path / "out" / "train" / "labels" / "a.txt").read_text().splitlines()
    assert [ln.split()[0] for ln in train_lines] == ["0", "0", "1"]
    assert train_lines[1] == "0 0.3 0.3 0.1 0.1"
    assert (tmp_path / "out" / "train" / "images" / "a.jpg").is_file()
    yaml = yolo_training.write_data_yaml(tmp_path / "out", counts).read_text()
    assert "train: train/images" in yaml and "val: valid/images" in yaml
    assert "0: item" in yaml and "1: trolley" in yaml and "2: person" in yaml


def test_a_label_with_an_unknown_class_stops_the_merge(tmp_path):
    src = make_dataset(tmp_path / "src", {"train": ["9 0.5 0.5 0.2 0.2"], "valid": []})
    with pytest.raises(TrainingDataError):
        yolo_training.merge_products_to_item(src, tmp_path / "out", NAMES)


def test_a_dataset_without_a_validation_split_is_refused(tmp_path):
    src = make_dataset(tmp_path / "src", {"train": ["0 0.5 0.5 0.2 0.2"]})
    counts = yolo_training.merge_products_to_item(src, tmp_path / "out", NAMES)
    with pytest.raises(TrainingDataError):
        yolo_training.write_data_yaml(tmp_path / "out", counts)


# --------------------------------------------------------------------------- the exported file


def test_the_layout_follows_the_shape_of_the_output():
    assert yolo_training.output_layout((1, 300, 6)) == "xyxy"
    assert yolo_training.output_layout((1, 7, 8400)) == "yolo"
    with pytest.raises(TrainingDataError):
        yolo_training.output_layout((1, 300, 9))


def test_the_run_options_name_the_file_the_classes_and_the_layout(tmp_path):
    f = tmp_path / "d.onnx"
    f.write_bytes(b"model")
    text = yolo_training.yolo_run_options(f, 640, "xyxy")
    assert "--detector d.onnx" in text and "--detector-sha256 " in text
    assert "--classes 0=item,1=trolley,2=person" in text
    assert "--detector-layout xyxy --detector-size 640x640" in text
    with pytest.raises(TrainingDataError):
        yolo_training.yolo_run_options(f, 640, "detr")


def exported(tmp_path, rows):
    return constant_onnx(tmp_path / "e.onnx", np.array([rows], np.float32))


def test_the_check_finds_boxes_the_way_the_camera_side_reads_them(tmp_path):
    ds = make_dataset(tmp_path / "ds", {"valid": ["0 0.5 0.5 0.2 0.2", "2 0.2 0.5 0.1 0.2"]})
    # a 640x480 picture sits at y 80..560 of the 640x640 square, so the first box is at
    # x 256..384, y 272..368 and the second at x 96..160, y 272..368
    model = exported(
        tmp_path,
        [[256, 272, 384, 368, 0.9, 0], [96, 272, 160, 368, 0.8, 1], [0, 0, 5, 5, 0.1, 0]],
    )
    report = yolo_training.check_export(model, ds)
    assert report["total"] == {"item": 1, "trolley": 0, "person": 1}
    assert report["found"] == {"item": 1, "trolley": 0, "person": 0}
    assert report["wrong_class"] == 1  # the person box was drawn, but as a trolley
    assert report["output_shape"] == [1, 3, 6]


def test_a_file_that_finds_nothing_scores_zero_found(tmp_path):
    ds = make_dataset(tmp_path / "ds", {"valid": ["0 0.5 0.5 0.2 0.2"]})
    report = yolo_training.check_export(exported(tmp_path, [[0, 0, 5, 5, 0.9, 0]]), ds)
    assert report["found"]["item"] == 0 and report["total"]["item"] == 1


def test_the_yolo_notebook_in_the_docs_is_the_current_one():
    shipped = (ROOT / "docs" / "testkit" / "train-yolo26.ipynb").read_text(encoding="utf-8")
    assert shipped == yolo_notebook.notebook_text(), (
        "Rebuild it: shelfledger-testkit make-yolo-notebook --out docs/testkit/train-yolo26.ipynb"
    )


def test_the_yolo_notebook_cells_run_as_python_and_use_helpers_that_exist():
    cells = [c for c in yolo_notebook.build_notebook()["cells"] if c["cell_type"] == "code"]
    sources = ["".join(c["source"]) for c in cells]
    namespace: dict = {}
    for source in sources:
        if source.startswith("!"):
            continue  # a Colab shell line
        compile(source, "cell", "exec")
    base, own = yolo_notebook._modules()
    exec(compile(base, "base", "exec"), namespace)  # noqa: S102
    exec(compile(own, "own", "exec"), namespace)  # noqa: S102
    for name in (
        "read_class_names",
        "merge_products_to_item",
        "write_data_yaml",
        "check_export",
        "output_layout",
        "yolo_run_options",
        "CLASSES",
    ):
        assert name in namespace and name in "\n".join(sources), name


# ------------------------------------------------------------------------------- Gemini


def crop(seed=1, w=90, h=140):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 255, (h, w, 3), dtype=np.uint8)


class FakeGoogle:
    """Answers like Google does; remembers what it was sent."""

    def __init__(self, dim=768, fail=0, code=None, shape="embedding"):
        self.dim, self.fail, self.code, self.shape = dim, fail, code, shape
        self.seen: list[tuple[dict, str]] = []

    def __call__(self, body, key, timeout):
        self.seen.append((body, key))
        if self.fail:
            self.fail -= 1
            if self.code:
                raise urllib.error.HTTPError("https://x", self.code, "no", {}, None)
            raise urllib.error.URLError("offline")
        data = body["content"]["parts"][0]["inline_data"]["data"]
        rng = np.random.default_rng(abs(hash(data)) % (2**32))
        values = rng.normal(size=self.dim).tolist()
        if self.shape == "embeddings":
            return {"embeddings": [{"values": values}]}
        if self.shape == "bad":
            return {"nothing": 1}
        return {"embedding": {"values": values}}


def embedder(google, **kw):
    kw.setdefault("workers", 2)
    return GeminiEmbedder(api_key=KEY, post=google, **kw)


def test_pictures_come_back_as_unit_vectors_and_the_same_picture_gives_the_same_vector():
    g = FakeGoogle()
    out = embedder(g).embed([crop(1), crop(2), crop(1)])
    assert out.shape == (3, 768) and out.dtype == np.float32
    assert np.allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-5)
    assert np.allclose(out[0], out[2]) and not np.allclose(out[0], out[1])


def test_the_request_has_a_small_jpeg_the_size_and_the_key_only_in_the_header_argument():
    g = FakeGoogle(dim=256)
    embedder(g, dim=256).embed([crop()])
    body, key = g.seen[0]
    part = body["content"]["parts"][0]["inline_data"]
    assert part["mime_type"] == "image/jpeg" and body["output_dimensionality"] == 256
    assert key == KEY and KEY not in json.dumps(body)


def test_the_name_says_how_the_vectors_were_made():
    assert embedder(FakeGoogle(), dim=1536).name == "gemini-embedding-2-1536-pad"


def test_both_answer_shapes_google_uses_are_read():
    assert vector_of({"embedding": {"values": [1.0, 2.0]}}, 2).tolist() == [1.0, 2.0]
    assert vector_of({"embeddings": [{"values": [1.0, 2.0]}]}, 2).tolist() == [1.0, 2.0]
    for bad in ({}, {"embedding": {"values": [1.0]}}, {"embedding": {"values": ["x", 1]}}, []):
        with pytest.raises((EmbedError, ValueError)):
            vector_of(bad, 2)


def test_an_answer_in_a_strange_shape_is_an_error_and_never_a_guess():
    with pytest.raises(EmbedError):
        embedder(FakeGoogle(shape="bad")).embed([crop()])


def test_a_busy_server_is_asked_again():
    g = FakeGoogle(fail=2, code=429)
    out = embedder(g, retries=2).embed([crop()])
    assert np.linalg.norm(out[0]) > 0.99 and len(g.seen) == 3


def test_too_many_calls_makes_it_slow_down_and_ask_again_until_google_is_happy():
    g = FakeGoogle(fail=5, code=429)
    waits: list[float] = []
    out = embedder(g, retries=0, sleep=waits.append).embed([crop()])
    assert np.linalg.norm(out[0]) > 0.99 and len(g.seen) == 6
    assert max(waits) > 1.0  # it really waited, and longer each time


def test_while_running_too_many_calls_gives_up_fast_so_the_camera_never_stalls():
    g = FakeGoogle(fail=99, code=429)
    out = embedder(g, fail_soft=True, retries=0, sleep=lambda s: None).embed([crop()])
    assert not out.any() and len(g.seen) == 2


def test_never_ending_too_many_calls_is_an_error_that_says_why_and_never_loops():
    g = FakeGoogle(fail=99, code=429)
    with pytest.raises(EmbedError) as err:
        embedder(g, retries=0, sleep=lambda s: None).embed([crop()])
    assert "429" in str(err.value) and KEY not in str(err.value) and len(g.seen) == 9


def test_a_refused_key_is_not_retried_and_the_message_never_holds_the_key():
    g = FakeGoogle(fail=5, code=403)
    with pytest.raises(EmbedError) as err:
        embedder(g, retries=3).embed([crop()])
    assert len(g.seen) == 1 and "403" in str(err.value) and KEY not in str(err.value)


def test_no_internet_while_running_gives_unknown_not_a_wrong_name():
    g = FakeGoogle(fail=99)
    e = embedder(g, fail_soft=True, retries=0)
    out = e.embed([crop(1), crop(2)])
    assert out.shape == (2, 768) and not out.any()  # all zero: matches nothing


def test_after_a_few_failures_it_stops_asking_for_a_moment():
    g = FakeGoogle(fail=99)
    e = embedder(g, fail_soft=True, retries=0, breaker_after=2, pause_s=60.0)
    e.embed([crop(1)])
    e.embed([crop(2)])
    asked = len(g.seen)
    out = e.embed([crop(3)])
    assert len(g.seen) == asked and not out.any()


def test_it_recovers_when_the_internet_is_back():
    g = FakeGoogle(fail=1)
    e = embedder(g, fail_soft=True, retries=0, breaker_after=5)
    assert not e.embed([crop(1)]).any()
    assert e.embed([crop(1)]).any()


def test_a_bad_size_or_setting_is_refused():
    for kw in ({"dim": 64}, {"dim": 5000}, {"timeout": 0.1}, {"workers": 0}):
        with pytest.raises(EmbedError):
            GeminiEmbedder(api_key=KEY, post=FakeGoogle(), **kw)


def test_the_key_comes_from_the_environment_or_the_env_file(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    env = tmp_path / ".env"
    env.write_text("OTHER=1\nGEMINI_API_KEY='abc123'\n")
    assert read_api_key(env) == "abc123"
    monkeypatch.setenv("GEMINI_API_KEY", " fromenv ")
    assert read_api_key(env) == "fromenv"


def test_a_missing_key_says_where_to_put_it(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    (tmp_path / ".env").write_text("GEMINI_API_KEY=\n")
    with pytest.raises(EmbedError, match=r"\.env"):
        read_api_key(tmp_path / ".env")
    with pytest.raises(EmbedError):
        read_api_key(tmp_path / "nothing-here")


def test_the_cli_builds_the_gemini_embedder_and_only_running_is_soft(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", KEY)
    base = {"gemini": True, "gemini_dim": 512, "onnx_model": None}
    running = cli._embedder(argparse.Namespace(command="run", **base))
    building = cli._embedder(argparse.Namespace(command="enroll", **base))
    assert running.name == building.name == "gemini-embedding-2-512-pad"
    assert running._soft and not building._soft
    with pytest.raises(EmbedError):
        cli._embedder(argparse.Namespace(command="run", **{**base, "onnx_model": "m.onnx"}))


def test_the_parser_knows_the_new_options():
    args = cli.build_parser().parse_args(
        [
            "run",
            "--config",
            "c.json",
            "--source",
            "v.mp4",
            "--detector",
            "d.onnx",
            "--detector-sha256",
            "0" * 64,
            "--gemini",
            "--gpu",
            "--naming-frames",
            "5",
        ]
    )
    assert args.gemini and args.gpu and args.naming_frames == 5 and args.gemini_dim == 768


# --------------------------------------------------------------------------------- GPU option


def test_without_a_gpu_request_only_the_processor_is_used():
    assert onnx_providers(False) == ["CPUExecutionProvider"]


def test_a_gpu_request_always_ends_with_the_processor():
    providers = onnx_providers(True)
    assert providers[-1] == "CPUExecutionProvider"
    assert set(providers) <= {"CUDAExecutionProvider", "DmlExecutionProvider", providers[-1]}


# ---------------------------------------------------------------------- naming from fewer pictures


def test_naming_frames_change_only_the_vote_settings():
    from tests.vision_scene import config

    cfg = cli._with_naming_frames(config(), 5)
    assert cfg.tuning.add_settle_frames == 5 and cfg.tuning.max_vote_frames == 9
    assert cfg.tuning.zone_dwell_s == config().tuning.zone_dwell_s
    assert cli._with_naming_frames(config(), 2).tuning.max_vote_frames == 8


# ------------------------------------------------------------------------- the softer basket rule


def packet_at(stage, x1, y1, x2, y2):
    return stage.pipeline._zone_of(Box(x1, y1, x2, y2))


def test_a_packet_mostly_inside_the_basket_counts_even_with_its_centre_on_the_rim():
    st = auto_stage()
    st.run(1.0, lambda t: [basket(0.05, 0.10, 0.45, 0.90)])
    # the opening is the basket box grown by the margin (x 0.03..0.47); this packet's centre
    # (0.48) is outside it, but 44% of the packet lies inside
    assert packet_at(st, 0.40, 0.40, 0.56, 0.70) == ("trolley", 0)


def test_a_packet_only_touching_the_basket_does_not_count():
    st = auto_stage()
    st.run(1.0, lambda t: [basket(0.05, 0.10, 0.45, 0.90)])
    assert packet_at(st, 0.49, 0.40, 0.70, 0.70) is None
    assert zone_at(st, 0.80, 0.50) is None


def test_the_overlap_needed_can_be_made_stricter():
    st = auto_stage(trolley_overlap_min=0.95)
    st.run(1.0, lambda t: [basket(0.05, 0.10, 0.45, 0.90)])
    assert packet_at(st, 0.40, 0.40, 0.56, 0.70) is None


# ------------------------------------------------------ the whole way: photos -> gallery -> names


class ColourGoogle:
    """A stand-in for Google whose vector depends on the colours of the picture it is sent."""

    def __init__(self, dim=768):
        self.dim = dim

    def __call__(self, body, key, timeout):
        import base64

        raw = base64.b64decode(body["content"]["parts"][0]["inline_data"]["data"])
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        small = cv2.resize(img, (4, 4), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
        values = np.resize(small - small.mean(), self.dim)
        return {"embedding": {"values": values.tolist()}}


def test_photos_become_a_gallery_and_a_new_picture_is_named_by_it(tmp_path, monkeypatch):
    import uuid

    from shelfledger.vision.gallery import Gallery
    from shelfledger.vision.recognize import Recognizer
    from tests.vision_images import packet

    monkeypatch.setattr(
        cli,
        "GeminiEmbedder",
        lambda **kw: GeminiEmbedder(api_key=KEY, post=ColourGoogle(kw["dim"]), **kw),
    )
    skus = [uuid.UUID(f"0000000{i}-0000-4000-8000-000000000000") for i in (1, 2, 3)]
    for n, sku in enumerate(skus):
        folder = tmp_path / "photos" / str(sku)
        folder.mkdir(parents=True)
        for v in range(3):
            cv2.imwrite(str(folder / f"{v}.jpg"), packet(n * 10, v))
    out = tmp_path / "gallery.json"
    code = cli.main(["enroll", "--photos", str(tmp_path / "photos"), "--out", str(out), "--gemini"])
    assert code == 0
    embedder = cli._embedder(
        argparse.Namespace(command="run", gemini=True, gemini_dim=768, onnx_model=None)
    )
    gallery = Gallery.load(out, sha256=Path(str(out) + ".sha256").read_text().split()[0])
    assert gallery.embedder_name == embedder.name
    recognizer = Recognizer(embedder, gallery)
    for n, sku in enumerate(skus):
        [ranked] = recognizer.recognize([packet(n * 10, 1)])
        assert ranked[0][0] == sku


def test_a_second_dataset_in_any_class_order_is_added_with_its_own_file_names(tmp_path):
    src = make_dataset(
        tmp_path / "src", {"train": ["0 0.5 0.5 0.2 0.2"], "valid": ["3 0.5 0.5 0.2 0.2"]}
    )
    counts = yolo_training.merge_products_to_item(src, tmp_path / "out", NAMES)
    extra = make_dataset(
        tmp_path / "extra",
        {
            "train": ["0 0.5 0.5 0.2 0.2", "2 0.3 0.3 0.1 0.1"],
            "test": ["1 0.5 0.5 0.4 0.4"],
        },
    )
    counts = yolo_training.add_dataset(
        extra, tmp_path / "out", ["item", "person", "trolley"], counts
    )
    assert counts["train"] == {"pictures": 2, "item": 2, "trolley": 1, "person": 0}
    assert counts["valid"] == {"pictures": 2, "item": 0, "trolley": 1, "person": 1}
    train = sorted(p.name for p in (tmp_path / "out" / "train" / "images").iterdir())
    assert train == ["a.jpg", "x_train_a.jpg"]
    lines = (tmp_path / "out" / "train" / "labels" / "x_train_a.txt").read_text().splitlines()
    assert [ln.split()[0] for ln in lines] == ["0", "1"]  # trolley was 2 there, 1 here
    assert (tmp_path / "out" / "valid" / "images" / "x_test_a.jpg").is_file()


class FakeDetector:
    """Finds two packets and a basket in every picture."""

    def detect(self, image):
        from shelfledger.vision.types import Box, Detection

        return [
            Detection(Box(0.1, 0.1, 0.3, 0.3), "item", 0.9),
            Detection(Box(0.25, 0.1, 0.45, 0.3), "item", 0.8),
            Detection(Box(0.5, 0.4, 0.9, 0.9), "trolley", 0.95),
        ]


def write_video(path: Path, seconds=3, fps=10):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (160, 120))
    for i in range(seconds * fps):
        frame = np.full((120, 160, 3), 40, np.uint8)
        cv2.rectangle(frame, (i * 4, 20), (i * 4 + 30, 80), (255, 255, 255), -1)
        writer.write(frame)
    writer.release()


def test_prelabel_draws_first_guess_boxes_in_the_training_format(tmp_path):
    from shelfledger.testkit import prelabel

    videos = tmp_path / "videos"
    videos.mkdir()
    write_video(videos / "new-1.mp4")
    (videos / "notes.txt").write_text("x")
    report = prelabel.prelabel_videos(
        videos, tmp_path / "out", FakeDetector(), pattern="new-*.mp4", every=0.5, min_change=1.0
    )
    assert report["videos"] == 1 and report["totals"]["pictures"] >= 3
    assert report["totals"]["item_boxes"] == 2 * report["totals"]["pictures"]
    assert report["totals"]["pictures_with_2_or_more_items"] == report["totals"]["pictures"]
    first = sorted((tmp_path / "out" / "labels").iterdir())[0].read_text().splitlines()
    assert [ln.split()[0] for ln in first] == ["0", "0", "1"]
    assert all(len(ln.split()) == 5 and 0 <= float(ln.split()[1]) <= 1 for ln in first)
    yaml = (tmp_path / "out" / "data.yaml").read_text()
    assert "0: item" in yaml and "1: trolley" in yaml and "2: person" in yaml
    assert len(list((tmp_path / "out" / "images").iterdir())) == report["totals"]["pictures"]


def test_prelabel_refuses_a_used_folder_and_a_folder_without_videos(tmp_path):
    from shelfledger.testkit import prelabel
    from shelfledger.testkit.common import KitError

    empty = tmp_path / "none"
    empty.mkdir()
    with pytest.raises(KitError):
        prelabel.prelabel_videos(empty, tmp_path / "o1", FakeDetector())
    (tmp_path / "used").mkdir()
    (tmp_path / "used" / "x").write_text("x")
    write_video(empty / "a.mp4")
    with pytest.raises(KitError):
        prelabel.prelabel_videos(empty, tmp_path / "used", FakeDetector())


def test_bad_crops_are_listed_by_reason_and_moved_only_when_asked(tmp_path):
    from shelfledger.testkit import badcrops

    rng = np.random.default_rng(0)
    folder = tmp_path / "crops" / "sku1"
    folder.mkdir(parents=True)
    cv2.imwrite(str(folder / "good.png"), rng.integers(0, 255, (200, 180, 3), np.uint8))
    cv2.imwrite(str(folder / "tiny.png"), rng.integers(0, 255, (40, 50, 3), np.uint8))
    cv2.imwrite(str(folder / "edge.png"), rng.integers(0, 255, (110, 400, 3), np.uint8))
    cv2.imwrite(str(folder / "blur.png"), np.full((200, 180, 3), 120, np.uint8))
    (folder / "broken.png").write_bytes(b"not a png")
    report = badcrops.find_bad(tmp_path / "crops")
    why = {f["file"].split("\\")[-1].split("/")[-1]: f["why"] for f in report["files"]}
    assert "good.png" not in why
    assert "small" in why["tiny.png"] and "narrow" in why["edge.png"]
    assert why["blur.png"] == ["blurred"] and why["broken.png"] == ["unreadable"]
    assert report["per_folder"]["sku1"]["pictures"] == 5 and (folder / "tiny.png").is_file()
    moved = badcrops.find_bad(tmp_path / "crops", move_to=tmp_path / "bad")
    assert moved["flagged"] == 4 and not (folder / "tiny.png").exists()
    assert (tmp_path / "bad" / "sku1" / "tiny.png").is_file() and (folder / "good.png").is_file()


def test_google_addresses_come_back_with_ipv4_first(monkeypatch):
    import socket

    from shelfledger.vision import gemini_embed as g

    both = [
        (socket.AF_INET6, 1, 6, "", ("2001:db8::1", 443, 0, 0)),
        (socket.AF_INET, 1, 6, "", ("192.0.2.1", 443)),
    ]
    monkeypatch.setattr(g, "_real_getaddrinfo", lambda host, *a, **k: list(both))
    assert [x[0] for x in g._ipv4_first(g.HOST, 443)] == [socket.AF_INET, socket.AF_INET6]
    assert g._ipv4_first("example.com", 443) == both  # other hosts are left alone
