"""The command line: every command end to end, on made-up photos, videos and a local server."""

import base64
import hashlib
import json
import os
import re
import stat
import threading
import uuid
from http.server import BaseHTTPRequestHandler, HTTPServer

import cv2
import numpy as np
import pytest

from shelfledger.vision import cli
from shelfledger.vision.calibrate import Calibrator
from shelfledger.vision.sender import load_private_key
from tests.vision_images import constant_onnx, packet, shot
from tests.vision_scene import (
    DEVICE,
    FPS,
    SKU_A,
    SKU_B,
    SLOTS_1,
    SLOTS_2,
    config,
    person,
    stock,
)

SHA = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731


def run(capsys, *argv):
    code = cli.main([str(a) for a in argv])
    out = capsys.readouterr()
    return code, out.out, out.err


def photos(root, skus, n=12, seed=0, packet_of=None):
    rng = np.random.default_rng(seed)
    for i, sku in enumerate(skus):
        d = root / str(sku)
        d.mkdir(parents=True, exist_ok=True)
        which = (packet_of or {}).get(sku, i)
        for k in range(n):
            cv2.imwrite(str(d / f"{k}.png"), shot(packet(100 + which), rng))
    return root


@pytest.fixture
def shop(tmp_path):
    skus = [uuid.uuid4() for _ in range(3)]
    root = photos(tmp_path / "photos", skus)
    code = cli.main(["enroll", "--photos", str(root), "--out", str(tmp_path / "g.npz")])
    assert code == 0
    return tmp_path, skus, root


# ===================================================================== keygen


def test_keygen_writes_a_private_key_and_prints_only_the_public_one(tmp_path, capsys):
    out = tmp_path / "cam.pem"
    code, text, _ = run(capsys, "keygen", "--out", out)
    assert code == 0 and stat.S_IMODE(os.stat(out).st_mode) == 0o600
    public = text.strip().splitlines()[-1]
    assert len(public) == 43 and "PRIVATE" not in text
    raw = load_private_key(out).public_key().public_bytes_raw()
    assert base64.urlsafe_b64decode(public + "=") == raw


def test_keygen_never_overwrites(tmp_path, capsys):
    out = tmp_path / "cam.pem"
    run(capsys, "keygen", "--out", out)
    before = out.read_bytes()
    code, _, err = run(capsys, "keygen", "--out", out)
    assert code == 2 and "Error" in err and out.read_bytes() == before


# ===================================================================== check-config


def test_check_config(tmp_path, capsys):
    p = tmp_path / "c.json"
    p.write_text(config().model_dump_json())
    code, text, _ = run(capsys, "check-config", "--config", p)
    assert code == 0 and json.loads(text) == {
        "device_id": str(DEVICE),
        "lanes": 2,
        "trolleys": 1,
        "lines": 1,
        "ok": True,
    }


def test_a_bad_config_is_a_clean_error(tmp_path, capsys):
    p = tmp_path / "c.json"
    p.write_text('{"version": 1, "password": "hunter2"}')
    code, _, err = run(capsys, "check-config", "--config", p)
    assert code == 2 and "hunter2" not in err
    code, _, err = run(capsys, "check-config", "--config", tmp_path / "missing.json")
    assert code == 2


# ===================================================================== enroll


def test_enroll_builds_a_pinned_gallery(shop, capsys):
    tmp, skus, root = shop
    code, text, _ = run(capsys, "enroll", "--photos", root, "--out", tmp / "g2.npz")
    report = json.loads(text)
    assert code == 0 and report["products"] == 3 and report["photos"] == 36
    assert report["sha256"] == SHA(tmp / "g2.npz")
    assert (tmp / "g2.npz.sha256").read_text().strip() == report["sha256"]
    assert report["products_with_fewer_than_3_photos"] == []


def test_enroll_with_augment_adds_copies_and_is_repeatable(shop, capsys):
    tmp, skus, root = shop
    run(capsys, "enroll", "--photos", root, "--out", tmp / "plain.npz")
    first = run(capsys, "enroll", "--photos", root, "--out", tmp / "a1.npz", "--augment", 4)
    second = run(capsys, "enroll", "--photos", root, "--out", tmp / "a2.npz", "--augment", 4)
    report = json.loads(first[1])
    assert report["photos"] == 36 * 5 and report["augmented_copies_per_picture"] == 4
    assert json.loads(second[1])["sha256"] == report["sha256"]  # same seed, same gallery
    other = run(
        capsys, "enroll", "--photos", root, "--out", tmp / "a3.npz", "--augment", 4, "--seed", 9
    )
    assert json.loads(other[1])["sha256"] != report["sha256"]
    with pytest.raises(SystemExit):  # more than 32 copies is refused
        run(capsys, "enroll", "--photos", root, "--out", tmp / "x.npz", "--augment", 99)


def test_enroll_flags_products_with_too_few_photos_and_skips_other_folders(tmp_path, capsys):
    sku = uuid.uuid4()
    photos(tmp_path / "p", [sku], n=2)
    (tmp_path / "p" / "not-a-sku").mkdir()
    (tmp_path / "p" / "not-a-sku" / "a.png").write_bytes(b"x")
    code, text, _ = run(capsys, "enroll", "--photos", tmp_path / "p", "--out", tmp_path / "g.npz")
    assert code == 0 and json.loads(text)["products_with_fewer_than_3_photos"] == [str(sku)]


def test_enroll_with_no_photos_is_an_error(tmp_path, capsys):
    (tmp_path / "p").mkdir()
    code, _, err = run(capsys, "enroll", "--photos", tmp_path / "p", "--out", tmp_path / "g.npz")
    assert code == 2 and "No labelled photos" in err and not (tmp_path / "g.npz").exists()


def test_a_model_needs_its_pin(tmp_path, capsys):
    photos(tmp_path / "p", [uuid.uuid4()])
    code, _, err = run(
        capsys, "enroll", "--photos", tmp_path / "p", "--out", tmp_path / "g.npz",
        "--onnx-model", tmp_path / "m.onnx",
    )  # fmt: skip
    assert code == 2 and "--onnx-sha256" in err


# ===================================================================== calibrate / eval


def test_calibrate_then_evaluate_on_other_photos(shop, capsys):
    tmp, skus, root = shop
    code, text, _ = run(
        capsys, "calibrate", "--gallery", tmp / "g.npz", "--photos", root,
        "--out", tmp / "cal.json", "--tracks-per-product", 80,
    )  # fmt: skip
    rep = json.loads(text)
    assert code == 0 and (tmp / "cal.json").exists()
    assert "_on_these_photos" in " ".join(rep) and "Measure on different photos" in rep["note"]
    Calibrator.load(tmp / "cal.json")
    fresh = photos(tmp / "fresh", skus, n=10, seed=77)
    code, text, _ = run(
        capsys, "eval-recognition", "--gallery", tmp / "g.npz", "--photos", fresh,
        "--calibrator", tmp / "cal.json",
    )  # fmt: skip
    rep = json.loads(text)
    assert code == 0 and rep["top1_accuracy"] > 0.9 and rep["wrong_auto_count"] == 0


def test_a_wrongly_labelled_folder_makes_the_evaluation_fail(shop, capsys):
    """Photos of product 0 filed under product 1's name: sure-but-wrong, so exit code 1."""
    tmp, skus, _ = shop
    Calibrator([0.0, 1.0], [0.0, 0.99]).save(tmp / "cal.json")
    liar = photos(tmp / "liar", [skus[1]], n=10, seed=5, packet_of={skus[1]: 0})
    code, text, _ = run(
        capsys, "eval-recognition", "--gallery", tmp / "g.npz", "--photos", liar,
        "--calibrator", tmp / "cal.json",
    )  # fmt: skip
    assert code == 1 and json.loads(text)["wrong_auto_count"] > 0
    code, _, _ = run(
        capsys, "eval-recognition", "--gallery", tmp / "g.npz", "--photos", liar,
        "--calibrator", tmp / "cal.json", "--max-wrong-auto", 10_000,
    )  # fmt: skip
    assert code == 0


def test_a_tampered_gallery_is_refused(shop, capsys):
    tmp, _, root = shop
    raw = bytearray((tmp / "g.npz").read_bytes())
    raw[len(raw) // 2] ^= 0xFF
    (tmp / "g.npz").write_bytes(bytes(raw))
    code, _, err = run(capsys, "eval-recognition", "--gallery", tmp / "g.npz", "--photos", root)
    assert code == 2 and "SHA-256" in err


def test_a_wrong_pin_is_refused(shop, capsys):
    tmp, _, root = shop
    code, _, err = run(
        capsys, "eval-recognition", "--gallery", tmp / "g.npz", "--photos", root,
        "--gallery-sha256", "0" * 64,
    )  # fmt: skip
    assert code == 2 and "SHA-256" in err


# ===================================================================== eval-events


def jl(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return path


def test_eval_events_passes_and_fails_on_unsafe_bills(tmp_path, capsys):
    add = {"type": "cart_add", "trolley_no": 7, "sku_id": "A", "quantity": 1}
    truth = jl(tmp_path / "t.jsonl", [{"t": 5, "payload": add}])
    good = jl(tmp_path / "g.jsonl", [{"t": 5, "payload": {**add, "confidence": 0.95}}])
    bad = jl(
        tmp_path / "b.jsonl", [{"t": 5, "payload": {**add, "sku_id": "B", "confidence": 0.95}}]
    )
    code, text, _ = run(capsys, "eval-events", "--truth", truth, "--predicted", good)
    assert code == 0 and json.loads(text)["by_type"]["cart_add"]["right"] == 1
    code, text, _ = run(capsys, "eval-events", "--truth", truth, "--predicted", bad)
    assert code == 1 and json.loads(text)["wrong_auto_bills"] == 1
    code, _, _ = run(
        capsys, "eval-events", "--truth", truth, "--predicted", bad, "--max-wrong-auto-bills", 1
    )
    assert code == 0


def test_eval_events_names_the_bad_line(tmp_path, capsys):
    ok = jl(tmp_path / "t.jsonl", [])
    broken = tmp_path / "p.jsonl"
    broken.write_text('{"t": 1, "payload": {"type": "put_back"}}\nSECRET not json\n')
    code, _, err = run(capsys, "eval-events", "--truth", ok, "--predicted", broken)
    assert code == 2 and "Line 2" in err and "SECRET" not in err


# ===================================================================== run


def video(path, seconds=8, size=(64, 48)):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), FPS, size)
    for _ in range(seconds * FPS):
        w.write(np.zeros((size[1], size[0], 3), np.uint8))
    w.release()
    return path


class Scripted:
    """A stand-in for the detector: a person takes one packet from rack 1 around second 4."""

    def __init__(self):
        self.n = 0

    def detect(self, image):
        t = self.n / FPS
        self.n += 1
        packets = 3 if t < 4.0 else 2
        out = stock(SLOTS_1, SKU_A, packets) + stock(SLOTS_2, SKU_B, 3)
        if 3.0 <= t < 5.5:
            out.append(person(0.12))
        return out


@pytest.fixture
def cfg(tmp_path):
    p = tmp_path / "cfg.json"
    p.write_text(config().model_dump_json())
    return p


def test_a_dry_run_on_a_recording_writes_events_that_eval_reads_back(
    tmp_path, cfg, capsys, monkeypatch
):
    monkeypatch.setattr(cli, "_detector", lambda args: Scripted())
    v, out = video(tmp_path / "v.avi"), tmp_path / "events.jsonl"
    code, text, _ = run(
        capsys, "run", "--config", cfg, "--source", v, "--detector", "x", "--detector-sha256", "x",
        "--dry-run", "--out", out,
    )  # fmt: skip
    summary = json.loads(text)
    assert code == 0 and summary["frames"] == 8 * FPS
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    counts = [r for r in rows if r["payload"]["type"] == "shelf_count"]
    assert len(counts) == 1 and counts[0]["payload"]["count_after"] == 2
    assert len(counts[0]["payload"]["candidates"]) == 1  # the person at the rack, by a random id
    assert 3.5 < counts[0]["t"] < 8
    code, text, _ = run(capsys, "eval-events", "--truth", out, "--predicted", out)
    assert code == 0 and json.loads(text)["by_type"]["shelf_count"]["right"] == 1


def test_a_dry_run_prints_to_the_screen_without_a_file(tmp_path, cfg, capsys, monkeypatch):
    monkeypatch.setattr(cli, "_detector", lambda args: Scripted())
    code, text, _ = run(
        capsys, "run", "--config", cfg, "--source", video(tmp_path / "v.avi"), "--detector", "x",
        "--detector-sha256", "x", "--dry-run", "--max-frames", 60,
    )  # fmt: skip
    assert code == 0 and '"type": "shelf_count"' not in text and "frames" in text


def test_trace_dir_is_written_and_does_not_change_the_events(tmp_path, cfg, capsys, monkeypatch):
    monkeypatch.setattr(cli, "_detector", lambda args: Scripted())
    v = video(tmp_path / "v.avi")
    outs = []
    for name in ("a", "b"):
        monkeypatch.setattr(cli, "_detector", lambda args: Scripted())
        out = tmp_path / f"{name}.jsonl"
        extra = ["--trace-dir", tmp_path / "trace"] if name == "b" else []
        code, _, _ = run(
            capsys, "run", "--config", cfg, "--source", v, "--detector", "x",
            "--detector-sha256", "x", "--dry-run", "--out", out, *extra,
        )  # fmt: skip
        assert code == 0
        text = re.sub(r'"(track_id|ts)": "[^"]+"', r'"\1": "-"', out.read_text())
        outs.append(text)
    assert outs[0] == outs[1] and (tmp_path / "trace" / "trace.jsonl").exists()


def test_a_real_onnx_detector_is_wired_in(tmp_path, cfg, capsys):
    model = constant_onnx(tmp_path / "d.onnx", np.zeros((1, 6, 10), np.float32))
    code, text, _ = run(
        capsys, "run", "--config", cfg, "--source", video(tmp_path / "v.avi", 2), "--detector",
        model, "--detector-sha256", SHA(model), "--dry-run",
    )  # fmt: skip
    assert code == 0 and json.loads(text)["frames"] == 2 * FPS


def test_the_model_pin_is_enforced_on_run(tmp_path, cfg, capsys):
    model = constant_onnx(tmp_path / "d.onnx", np.zeros((1, 6, 10), np.float32))
    code, _, err = run(
        capsys, "run", "--config", cfg, "--source", video(tmp_path / "v.avi", 1), "--detector",
        model, "--detector-sha256", "0" * 64, "--dry-run",
    )  # fmt: skip
    assert code == 2 and "SHA-256" in err


@pytest.mark.parametrize(
    "extra",
    [
        ["--classes", "0=cat"],
        ["--classes", "x=person"],
        ["--detector-size", "big"],
        ["--detector-layout", "nope"],
    ],
)
def test_bad_detector_options_are_clean_errors(tmp_path, cfg, capsys, extra):
    model = constant_onnx(tmp_path / "d.onnx", np.zeros((1, 6, 10), np.float32))
    argv = ["run", "--config", cfg, "--source", video(tmp_path / "v.avi", 1), "--detector",
            model, "--detector-sha256", SHA(model), "--dry-run", *extra]  # fmt: skip
    try:
        code, _, _ = run(capsys, *argv)
    except SystemExit as exit_:  # argparse rejecting a bad choice
        code = exit_.code
    assert code == 2


def test_running_for_real_needs_a_server_and_a_key(tmp_path, cfg, capsys, monkeypatch):
    monkeypatch.setattr(cli, "_detector", lambda args: Scripted())
    monkeypatch.delenv("SHELFLEDGER_SERVER", raising=False)
    monkeypatch.delenv("SHELFLEDGER_DEVICE_KEY", raising=False)
    code, _, err = run(
        capsys, "run", "--config", cfg, "--source", video(tmp_path / "v.avi", 1), "--detector", "x",
        "--detector-sha256", "x",
    )  # fmt: skip
    assert code == 2 and "--server" in err


def test_a_plain_http_server_that_is_not_local_is_refused(tmp_path, cfg, capsys, monkeypatch):
    monkeypatch.setattr(cli, "_detector", lambda args: Scripted())
    key = tmp_path / "k.pem"
    cli.main(["keygen", "--out", str(key)])
    capsys.readouterr()
    code, _, err = run(
        capsys, "run", "--config", cfg, "--source", video(tmp_path / "v.avi", 1), "--detector", "x",
        "--detector-sha256", "x", "--server", "http://shop.example", "--key", key,
    )  # fmt: skip
    assert code == 2 and "https" in err


def test_a_stream_password_never_appears_in_an_error(tmp_path, cfg, capsys, monkeypatch):
    monkeypatch.setattr(cli, "_detector", lambda args: Scripted())
    code, _, err = run(
        capsys, "run", "--config", cfg, "--source", "rtsp://admin:s3cret@127.0.0.1:1/live",
        "--detector", "x", "--detector-sha256", "x", "--dry-run",
    )  # fmt: skip
    assert code == 2 and "s3cret" not in err and "admin" not in err


def test_the_stream_address_can_come_from_the_environment(tmp_path, cfg, capsys, monkeypatch):
    monkeypatch.setattr(cli, "_detector", lambda args: Scripted())
    monkeypatch.setenv("CAM_URL", str(video(tmp_path / "v.avi", 1)))
    code, text, _ = run(
        capsys, "run", "--config", cfg, "--source-env", "CAM_URL", "--detector", "x",
        "--detector-sha256", "x", "--dry-run",
    )  # fmt: skip
    assert code == 0 and json.loads(text)["frames"] == FPS
    monkeypatch.delenv("CAM_URL")
    code, _, err = run(
        capsys, "run", "--config", cfg, "--source-env", "CAM_URL", "--detector", "x",
        "--detector-sha256", "x", "--dry-run",
    )  # fmt: skip
    assert code == 2 and "not set" in err


def test_no_source_at_all_is_an_error(tmp_path, cfg, capsys, monkeypatch):
    monkeypatch.setattr(cli, "_detector", lambda args: Scripted())
    code, _, err = run(
        capsys, "run", "--config", cfg, "--detector", "x", "--detector-sha256", "x", "--dry-run"
    )
    assert code == 2 and "--source" in err


# ===================================================================== a failing detector


class Broken:
    def detect(self, image):
        from shelfledger.vision.embed import EmbedError

        raise EmbedError("no")


def test_a_detector_that_keeps_failing_stops_the_run_loudly():
    from collections import Counter

    from shelfledger.vision.embed import EmbedError
    from shelfledger.vision.pipeline import Pipeline
    from shelfledger.vision.sources import synthetic_frame
    from shelfledger.vision.types import TimedFrame
    from tests.vision_scene import T0

    frames = [TimedFrame(T0, synthetic_frame()) for _ in range(100)]
    pipe = Pipeline(config(), ids=cli.LocalIds(), recognize=None, calibrator=None)
    with pytest.raises(EmbedError):
        cli.process_stream(frames, Broken(), pipe, lambda e, t: None, max_bad_frames_in_a_row=5)

    class Flaky:
        n = 0

        def detect(self, image):
            self.n += 1
            if self.n % 3 == 0:
                raise EmbedError("one bad frame")
            return []

    stats = cli.process_stream(frames, Flaky(), pipe, lambda e, t: None, max_bad_frames_in_a_row=5)
    assert isinstance(stats, Counter) and stats["bad_frames"] == 33 and stats["frames"] == 67


# ===================================================================== against a server


class _Api:
    def __init__(self):
        self.seen = []
        self.issued = []
        outer = self

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                payload = json.loads(body)
                outer.seen.append((dict(self.headers), payload))
                answer = {"ok": 1}
                if payload["type"] == "track_open":
                    outer.issued.append(str(uuid.uuid4()))
                    answer = {"track_id": outer.issued[-1]}
                raw = json.dumps(answer).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *a):
                pass

        self.httpd = HTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


def test_a_live_run_signs_and_sends_events_to_the_server(tmp_path, cfg, capsys, monkeypatch):
    monkeypatch.setattr(cli, "_detector", lambda args: Scripted())
    key = tmp_path / "k.pem"
    cli.main(["keygen", "--out", str(key)])
    capsys.readouterr()
    api = _Api()
    try:
        code, text, _ = run(
            capsys, "run", "--config", cfg, "--source", video(tmp_path / "v.avi"),
            "--detector", "x", "--detector-sha256", "x", "--server", api.url, "--key", key,
        )  # fmt: skip
    finally:
        api.close()
    summary = json.loads(text)
    assert code == 0 and summary["unsent"] == 0 and summary["sender"]["sent"] >= 1
    types = [p["type"] for _, p in api.seen]
    assert "track_open" in types and "shelf_count" in types
    assert types.index("track_open") < types.index("shelf_count")  # the person's id comes first
    headers, _ = api.seen[0]
    assert headers["X-Device-Id"] == str(DEVICE) and len(headers["X-Signature"]) == 86
    count = next(p for _, p in api.seen if p["type"] == "shelf_count")
    assert [c["track_id"] for c in count["candidates"]] == api.issued  # the server's own id


def test_the_detector_contain_option_reaches_the_detector(tmp_path):
    args = cli.build_parser().parse_args(
        [
            "run",
            "--config",
            "c",
            "--detector",
            "d",
            "--detector-sha256",
            "s",
            "--detector-contain",
            "1.0",
        ]
    )
    assert args.detector_contain == 1.0
    default = cli.build_parser().parse_args(
        ["run", "--config", "c", "--detector", "d", "--detector-sha256", "s"]
    )
    assert default.detector_contain == 0.8
