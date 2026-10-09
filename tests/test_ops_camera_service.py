"""The camera as a long-running service: clean stop on SIGTERM, honest exit codes."""

import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections import Counter
from datetime import UTC, datetime, timedelta

import pytest

from shelfledger.vision import cli
from shelfledger.vision.embed import EmbedError
from shelfledger.vision.sources import synthetic_frame
from shelfledger.vision.types import TimedFrame
from tests.test_vision_cli import Scripted, _Api, run, video
from tests.vision_scene import config

T0 = datetime(2026, 10, 5, 12, 0, tzinfo=UTC)


@pytest.fixture
def cfg(tmp_path):
    p = tmp_path / "cfg.json"
    p.write_text(config().model_dump_json())
    return p


class Frames:
    """A stand-in for CaptureSource: `count` pictures, or for ever when count is None."""

    count: int | None = 5
    delay = 0.0
    closed = 0

    def __init__(self, spec, max_fps=None):
        self.spec = spec

    def __iter__(self):
        n = 0
        while self.count is None or n < self.count:
            if self.delay:
                time.sleep(self.delay)
            yield TimedFrame(T0 + timedelta(seconds=n * 0.2), synthetic_frame())
            n += 1

    def close(self):
        type(self).closed += 1


class Blank:
    def detect(self, image):
        return []


@pytest.fixture
def fake_source(monkeypatch):
    class Source(Frames):
        pass

    Source.closed = 0
    monkeypatch.setattr(cli, "CaptureSource", Source)
    monkeypatch.setattr(cli, "_detector", lambda args: Blank())
    return Source


def go(capsys, cfg, source, *extra):
    return run(
        capsys, "run", "--config", cfg, "--source", source, "--detector", "x",
        "--detector-sha256", "x", "--dry-run", *extra,
    )  # fmt: skip


# ------------------------------------------------------------------ exit codes


def test_a_live_camera_that_stops_giving_pictures_is_exit_3(cfg, capsys, fake_source):
    fake_source.count = 4
    code, text, _ = go(capsys, cfg, "camera:0")
    assert code == cli.EXIT_SOURCE_LOST == 3
    assert json.loads(text)["frames"] == 4  # the summary is still printed
    assert fake_source.closed == 1


def test_a_lost_network_stream_is_exit_3_too(cfg, capsys, fake_source):
    fake_source.count = 2
    code, _, _ = go(capsys, cfg, "rtsp://127.0.0.1:1/live")
    assert code == 3


def test_a_recording_that_ends_is_a_normal_finish(tmp_path, cfg, capsys, monkeypatch):
    monkeypatch.setattr(cli, "_detector", lambda args: Scripted())
    code, _, _ = go(capsys, cfg, video(tmp_path / "v.avi", 2))
    assert code == 0


def test_a_bounded_live_run_is_a_normal_finish(cfg, capsys, fake_source):
    fake_source.count = None
    code, text, _ = go(capsys, cfg, "camera:0", "--max-frames", "3")
    assert code == 0 and json.loads(text)["frames"] == 3


def test_a_detector_that_keeps_failing_is_exit_4_with_a_summary(cfg, capsys, monkeypatch):
    class Broken:
        def detect(self, image):
            raise EmbedError("model refused the picture")

    fake = type("S", (Frames,), {"count": 200, "closed": 0})
    monkeypatch.setattr(cli, "CaptureSource", fake)
    monkeypatch.setattr(cli, "_detector", lambda args: Broken())
    code, text, err = go(capsys, cfg, "camera:0")
    assert code == cli.EXIT_DETECTOR_FAILED == 4
    assert "model refused" in err and json.loads(text)["bad_frames"] == 50
    assert fake.closed == 1


def test_setup_mistakes_stay_exit_2(cfg, capsys, fake_source):
    code, _, err = go(capsys, cfg, "ftp://x/y")
    assert code == 2 and "Only rtsp" in err


# ------------------------------------------------------------------ stopping on request


def test_sigterm_finishes_cleanly_and_restores_the_old_handlers(cfg, capsys, fake_source):
    fake_source.count = None
    fake_source.delay = 0.01
    before = signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGINT)
    threading.Timer(0.3, lambda: os.kill(os.getpid(), signal.SIGTERM)).start()
    code, text, _ = go(capsys, cfg, "camera:0")
    assert code == 0  # asked to stop is not a failure
    assert json.loads(text)["frames"] >= 1 and fake_source.closed == 1
    assert (signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGINT)) == before


def test_sigint_is_a_clean_stop_too(cfg, capsys, fake_source):
    fake_source.count = None
    fake_source.delay = 0.01
    threading.Timer(0.3, lambda: os.kill(os.getpid(), signal.SIGINT)).start()
    code, _, _ = go(capsys, cfg, "camera:0")
    assert code == 0


def test_stop_beats_source_lost(cfg, capsys, fake_source):
    """A source that ends right as the stop arrives is still a requested stop."""
    fake_source.count = 3
    stop = threading.Event()
    stop.set()
    frames = list(cli._until_stopped(fake_source(None), stop))
    assert frames == []


def test_until_stopped_passes_everything_while_not_stopped():
    stop = threading.Event()
    assert len(list(cli._until_stopped([1, 2, 3], stop))) == 3


def test_stop_handlers_do_nothing_off_the_main_thread():
    result = []

    def inside():
        with cli._StopSignals(threading.Event()):
            result.append("ran")

    t = threading.Thread(target=inside)
    t.start()
    t.join()
    assert result == ["ran"]


def test_unsent_events_at_shutdown_are_reported(tmp_path, cfg, capsys, monkeypatch, caplog):
    """Nobody is listening on the address: events cannot be delivered, and that is said."""
    monkeypatch.setattr(cli, "_detector", lambda args: Scripted())
    key = tmp_path / "k.pem"
    cli.main(["keygen", "--out", str(key)])
    capsys.readouterr()
    with caplog.at_level("WARNING", logger="shelfledger.vision"):
        code, text, _ = run(
            capsys, "run", "--config", cfg, "--source", video(tmp_path / "v.avi"),
            "--detector", "x", "--detector-sha256", "x", "--server", "http://127.0.0.1:1",
            "--key", key,
        )  # fmt: skip
    summary = json.loads(text)
    assert code == 0 and summary["unsent"] >= 1
    assert "lost" in caplog.text and "memory" in caplog.text


def test_nothing_is_reported_lost_when_all_events_were_sent(
    tmp_path, cfg, capsys, monkeypatch, caplog
):
    monkeypatch.setattr(cli, "_detector", lambda args: Scripted())
    key = tmp_path / "k.pem"
    cli.main(["keygen", "--out", str(key)])
    capsys.readouterr()
    api = _Api()
    try:
        with caplog.at_level("WARNING", logger="shelfledger.vision"):
            code, text, _ = run(
                capsys, "run", "--config", cfg, "--source", video(tmp_path / "v.avi"),
                "--detector", "x", "--detector-sha256", "x", "--server", api.url, "--key", key,
            )  # fmt: skip
    finally:
        api.close()
    assert code == 0 and json.loads(text)["unsent"] == 0 and "lost" not in caplog.text


# ------------------------------------------------------------------ the real process


def test_the_real_command_stops_on_sigterm_with_exit_0(tmp_path, cfg):
    """A separate process on an endless picture source: SIGTERM must end it with code 0."""
    runner = tmp_path / "runner.py"
    runner.write_text(
        "import sys, time\n"
        "from datetime import UTC, datetime\n"
        "from shelfledger.vision import cli\n"
        "from shelfledger.vision.sources import synthetic_frame\n"
        "from shelfledger.vision.types import TimedFrame\n"
        "class Src:\n"
        "    def __init__(self, spec, max_fps=None): pass\n"
        "    def __iter__(self):\n"
        "        while True:\n"
        "            time.sleep(0.02)\n"
        "            yield TimedFrame(datetime.now(UTC), synthetic_frame())\n"
        "    def close(self): pass\n"
        "class Det:\n"
        "    def detect(self, image): return []\n"
        "cli.CaptureSource = Src\n"
        "cli._detector = lambda args: Det()\n"
        "print('ready', flush=True)\n"
        "sys.exit(cli.main(sys.argv[1:]))\n"
    )
    proc = subprocess.Popen(
        [sys.executable, str(runner), "run", "--config", str(cfg), "--source", "camera:0",
         "--detector", "x", "--detector-sha256", "x", "--dry-run"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )  # fmt: skip
    try:
        assert proc.stdout.readline().strip() == "ready"
        time.sleep(0.5)
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=15) == 0
        summary = json.loads(proc.stdout.read())
        assert summary["frames"] >= 1
        assert "stop requested: finished cleanly" in proc.stderr.read()
    finally:
        if proc.poll() is None:
            proc.kill()


def test_counter_is_what_process_stream_returns_on_an_immediate_stop():
    stop = threading.Event()
    stop.set()
    from shelfledger.vision.pipeline import Pipeline

    pipe = Pipeline(config(), ids=cli.LocalIds(), recognize=None, calibrator=None)
    stats = cli.process_stream(
        cli._until_stopped([TimedFrame(T0, synthetic_frame())], stop),
        Blank(),
        pipe,
        lambda e, t: None,
    )
    assert isinstance(stats, Counter) and not stats


def test_a_keyboard_interrupt_that_reaches_the_loop_is_a_requested_stop(
    cfg, capsys, fake_source, monkeypatch
):
    """When the handlers are not in place (embedding, odd platforms) Ctrl+C arrives as an
    exception: still a clean stop, not 'the camera was lost'."""

    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "process_stream", interrupted)
    code, text, _ = go(capsys, cfg, "camera:0")
    assert code == 0 and "pipeline" in json.loads(text)
    assert fake_source.closed == 1
