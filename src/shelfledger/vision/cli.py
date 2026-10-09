"""shelfledger-vision: set up, measure and run a camera.

keygen            make this camera's signing key (the public half is registered by an admin)
check-config      check a camera settings file
enroll            build the product gallery from labelled photos
calibrate         learn honest confidence from labelled photos
eval-recognition  measure product recognition on photos the gallery has not seen
eval-events       compare reported events with what really happened
run               watch a camera / stream / recorded video and report events
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import sys
import threading
import time
from base64 import urlsafe_b64encode
from collections import Counter
from collections.abc import Callable, Iterable
from datetime import datetime
from pathlib import Path
from uuid import UUID, uuid4

from shelfledger.identity import generate_device_keypair
from shelfledger.vision import evalkit
from shelfledger.vision.calibrate import CalibrationError, Calibrator
from shelfledger.vision.config import ConfigError, load_config
from shelfledger.vision.detect import Detector, OnnxDetector
from shelfledger.vision.embed import ColorGridEmbedder, Embedder, EmbedError, OnnxEmbedder
from shelfledger.vision.events import OutEvent
from shelfledger.vision.gallery import Gallery, GalleryError
from shelfledger.vision.pipeline import Pipeline, TrackIds, crop_recognizer
from shelfledger.vision.recognize import Recognizer
from shelfledger.vision.sender import (
    DeviceClient,
    EventSender,
    SenderError,
    TrackIdSource,
    load_private_key,
    write_private_key,
)
from shelfledger.vision.sources import CaptureSource, SourceError, SourceSpec, redact_url
from shelfledger.vision.types import TimedFrame

log = logging.getLogger("shelfledger.vision")

# `run` exit codes, for a service manager: 0 stopped on request or a recording ended (do not
# restart), 2 wrong setup (do not restart: it would fail again), 3 a live camera or stream
# stopped giving pictures, 4 the detector kept failing (both: restart is the right reaction)
EXIT_SOURCE_LOST = 3
EXIT_DETECTOR_FAILED = 4
EXPECTED_ERRORS = (
    ConfigError,
    GalleryError,
    CalibrationError,
    EmbedError,
    SenderError,
    SourceError,
    evalkit.EvalDataError,
    OSError,
)


# ---------------------------------------------------------------------------- the main loop


class LocalIds:
    """Track IDs made on this machine, for dry runs that never contact the server."""

    def open_track(self) -> UUID | None:
        return uuid4()


def process_stream(
    frames: Iterable[TimedFrame],
    detector: Detector,
    pipeline: Pipeline,
    emit: Callable[[OutEvent, float], None],
    *,
    max_frames: int | None = None,
    max_bad_frames_in_a_row: int = 50,
    stats: Counter[str] | None = None,
) -> Counter[str]:
    """Pictures in, events out. A damaged frame is skipped; a detector that keeps failing stops
    the run loudly instead of watching nothing while looking healthy."""
    stats = Counter() if stats is None else stats  # a caller may keep it even if we raise
    first: datetime | None = None
    bad_run = 0
    for n, frame in enumerate(frames):
        if max_frames is not None and n >= max_frames:
            break
        if frame.image is None:
            continue
        first = first or frame.ts
        try:
            detections = detector.detect(frame.image)
        except EmbedError:
            stats["bad_frames"] += 1
            bad_run += 1
            if bad_run >= max_bad_frames_in_a_row:
                raise
            continue
        bad_run = 0
        stats["frames"] += 1
        for event in pipeline.process(frame.ts, detections, frame.image):
            stats[f"event_{event.type}"] += 1
            emit(event, (frame.ts - first).total_seconds())
    return stats


def _until_stopped(frames: Iterable[TimedFrame], stop: threading.Event) -> Iterable[TimedFrame]:
    """The same pictures, but ending after the frame in hand once a stop was asked for."""
    for frame in frames:
        if stop.is_set():
            return
        yield frame


class _StopSignals:
    """While active, SIGTERM and SIGINT ask the run to finish cleanly instead of killing it.
    Only possible on the main thread; elsewhere (tests, embedding) it does nothing."""

    def __init__(self, stop: threading.Event) -> None:
        self._stop, self._old = stop, {}

    def __enter__(self):
        for name in ("SIGTERM", "SIGINT"):
            try:
                self._old[name] = signal.signal(getattr(signal, name), lambda *_: self._stop.set())
            except ValueError:  # not the main thread
                pass
        return self

    def __exit__(self, *exc) -> None:
        for name, handler in self._old.items():
            signal.signal(getattr(signal, name), handler)


# ------------------------------------------------------------------------------- builders


def _embedder(args) -> Embedder:
    if getattr(args, "onnx_model", None):
        if not args.onnx_sha256:
            raise EmbedError("--onnx-sha256 is required with --onnx-model.")
        return OnnxEmbedder(args.onnx_model, sha256=args.onnx_sha256, size=args.onnx_size)
    return ColorGridEmbedder()


def _add_embedder_options(p: argparse.ArgumentParser) -> None:
    p.add_argument("--onnx-model", help="an image-embedding model (ONNX); default: built-in")
    p.add_argument("--onnx-sha256", help="the SHA-256 of that model file")
    p.add_argument("--onnx-size", type=int, default=224)


def _detector(args) -> Detector:
    classes: dict[int, str] = {}
    for part in args.classes.split(","):
        number, _, role = part.partition("=")
        if not number.strip().isdigit() or role.strip() not in ("person", "item"):
            raise EmbedError("--classes looks like '0=person,1=item'.")
        classes[int(number)] = role.strip()
    width, _, height = args.detector_size.partition("x")
    if not (width.isdigit() and height.isdigit()):
        raise EmbedError("--detector-size looks like 640x640.")
    return OnnxDetector(
        args.detector,
        sha256=args.detector_sha256,
        classes=classes,  # type: ignore[arg-type]
        layout=args.detector_layout,
        size=(int(width), int(height)),
        score_min=args.detector_score_min,
    )


# ------------------------------------------------------------------------------- commands


def _print(data) -> None:
    print(json.dumps(data, indent=2, sort_keys=True, default=str))


def cmd_keygen(args) -> int:
    private, public = generate_device_keypair()
    write_private_key(args.out, private)
    print(f"Wrote the private key to {args.out} (owner-only). Keep it on this machine.")
    print("Give this PUBLIC key to an admin to register the camera:")
    print(urlsafe_b64encode(public).decode().rstrip("="))
    return 0


def cmd_check_config(args) -> int:
    cfg = load_config(args.config)
    _print(
        {
            "device_id": str(cfg.device_id),
            "lanes": len(cfg.lanes),
            "trolleys": len(cfg.trolleys),
            "lines": len(cfg.lines),
            "ok": True,
        }
    )
    return 0


def cmd_enroll(args) -> int:
    embedder = _embedder(args)
    gallery = Gallery(embedder.name, embedder.dim)
    root = Path(args.photos)
    small: list[str] = []
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        try:
            sku = UUID(folder.name)
        except ValueError:
            continue
        images = [
            im
            for im in (evalkit.read_photo(p) for p in evalkit.photo_paths(folder))
            if im is not None
        ]
        if not images:
            continue
        gallery.add(sku, embedder.embed(images))
        if len(images) < 3:
            small.append(folder.name)
    if not len(gallery):
        raise GalleryError("No labelled photos found (folders named after SKU IDs).")
    digest = gallery.save(args.out)
    _print(
        {
            "products": len(gallery.skus()),
            "photos": len(gallery),
            "embedder": embedder.name,
            "sha256": digest,
            "products_with_fewer_than_3_photos": small,
        }
    )
    return 0


def _recognizer(args) -> Recognizer:
    embedder = _embedder(args)
    gallery = Gallery.load(args.gallery, sha256=args.gallery_sha256, embedder_name=embedder.name)
    return Recognizer(embedder, gallery)


def cmd_calibrate(args) -> int:
    recognizer = _recognizer(args)
    tracks = evalkit.make_tracks(
        Path(args.photos),
        recognizer,
        frames_per_track=args.frames_per_track,
        tracks_per_product=args.tracks_per_product,
        seed=args.seed,
    )
    calibrator = evalkit.fit_calibrator(tracks)
    calibrator.save(args.out)
    before = evalkit.evaluate_recognition(tracks)
    after = evalkit.evaluate_recognition(tracks, calibrator=calibrator)
    _print(
        {
            "tracks": len(tracks),
            "calibration_error_before_on_these_photos": round(before.calibration_error, 4),
            "calibration_error_after_on_these_photos": round(after.calibration_error, 4),
            "note": "Measure on different photos with eval-recognition before trusting this.",
        }
    )
    return 0


def cmd_eval_recognition(args) -> int:
    recognizer = _recognizer(args)
    calibrator = Calibrator.load(args.calibrator) if args.calibrator else None
    tracks = evalkit.make_tracks(
        Path(args.photos),
        recognizer,
        frames_per_track=args.frames_per_track,
        tracks_per_product=args.tracks_per_product,
        seed=args.seed,
    )
    report = evalkit.evaluate_recognition(tracks, calibrator=calibrator)
    _print(report.as_dict())
    return 1 if report.wrong_auto_count + report.unknown_auto_count > args.max_wrong_auto else 0


def cmd_eval_events(args) -> int:
    truth = evalkit.facts_from_jsonl(Path(args.truth))
    predicted = evalkit.facts_from_jsonl(Path(args.predicted))
    report = evalkit.compare_events(truth, predicted, tolerance_s=args.tolerance)
    _print(report.as_dict())
    return 1 if report.wrong_auto_bills > args.max_wrong_auto_bills else 0


def _source_text(args) -> str:
    if args.source_env:
        value = os.environ.get(args.source_env)
        if not value:
            raise SourceError("The source environment variable is not set.")
        return value
    if not args.source:
        raise SourceError("Give --source or --source-env.")
    return args.source


def cmd_run(args) -> int:
    cfg = load_config(args.config)
    spec = SourceSpec.parse(_source_text(args))
    detector = _detector(args)
    recognize = None
    calibrator = Calibrator.load(args.calibrator) if args.calibrator else None
    if args.gallery:
        recognize = crop_recognizer(_recognizer(args))
    else:
        log.warning("no gallery: items will be counted on racks but never named")
    stop = threading.Event()
    sender: EventSender | None = None
    pump: threading.Thread | None = None
    out_file = None
    if args.dry_run:
        ids: TrackIds = LocalIds()
        out_file = open(args.out, "w", encoding="utf-8") if args.out else None  # noqa: SIM115

        def emit(event: OutEvent, t: float) -> None:
            line = json.dumps({"t": round(t, 3), "payload": event.payload}, sort_keys=True)
            (out_file.write(line + "\n") if out_file else print(line))

    else:
        server = args.server or os.environ.get("SHELFLEDGER_SERVER", "")
        key_path = args.key or os.environ.get("SHELFLEDGER_DEVICE_KEY", "")
        if not server or not key_path:
            raise SenderError("Give --server and --key (or SHELFLEDGER_SERVER / _DEVICE_KEY).")
        password = os.environ.get("SHELFLEDGER_DEVICE_KEY_PASSWORD")
        key = load_private_key(key_path, password.encode() if password else None)
        client = DeviceClient(server, cfg.device_id, key)
        ids = TrackIdSource(client)
        sender = EventSender(client)

        def emit(event: OutEvent, t: float) -> None:
            sender.submit(event)

        def pump_loop() -> None:
            while not stop.is_set():
                sender.pump()
                time.sleep(0.05)
            sender.pump()

        pump = threading.Thread(target=pump_loop, name="event-sender", daemon=True)
        pump.start()

    pipeline = Pipeline(cfg, ids=ids, recognize=recognize, calibrator=calibrator)
    source = CaptureSource(spec, max_fps=args.max_fps)
    stop_requested = threading.Event()
    exit_code = 0
    stats: Counter[str] = Counter()
    log.info("watching %s", spec.label())
    try:
        with _StopSignals(stop_requested):
            process_stream(
                _until_stopped(source, stop_requested),
                detector,
                pipeline,
                emit,
                max_frames=args.max_frames,
                stats=stats,
            )
    except KeyboardInterrupt:
        stop_requested.set()
    except EmbedError as err:
        print(f"Error: {redact_url(str(err))}", file=sys.stderr)
        exit_code = EXIT_DETECTOR_FAILED
    finally:
        source.close()
        stop.set()
        if pump is not None:
            pump.join(timeout=10)
        if out_file is not None:
            out_file.close()
    if exit_code == 0 and not stop_requested.is_set():
        if spec.kind != "file" and args.max_frames is None:
            log.error("the live source stopped giving pictures")
            exit_code = EXIT_SOURCE_LOST
    if stop_requested.is_set():
        log.info("stop requested: finished cleanly")
    summary = dict(stats)
    summary["pipeline"] = dict(pipeline.stats)
    if sender is not None:
        summary["sender"] = dict(sender.stats)
        summary["unsent"] = len(sender)
        if len(sender):
            log.warning(
                "%d event(s) could not be delivered before shutdown and are lost "
                "(the queue is kept in memory only)",
                len(sender),
            )
    _print(summary)
    return exit_code


# --------------------------------------------------------------------------------- parser


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="shelfledger-vision", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("keygen")
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_keygen)

    p = sub.add_parser("check-config")
    p.add_argument("--config", required=True)
    p.set_defaults(func=cmd_check_config)

    p = sub.add_parser("enroll")
    p.add_argument("--photos", required=True, help="folders named after SKU IDs, holding photos")
    p.add_argument("--out", required=True)
    _add_embedder_options(p)
    p.set_defaults(func=cmd_enroll)

    for name, func in (("calibrate", cmd_calibrate), ("eval-recognition", cmd_eval_recognition)):
        p = sub.add_parser(name)
        p.add_argument("--gallery", required=True)
        p.add_argument("--gallery-sha256")
        p.add_argument("--photos", required=True)
        p.add_argument("--frames-per-track", type=int, default=5)
        p.add_argument("--tracks-per-product", type=int, default=50)
        p.add_argument("--seed", type=int, default=0)
        _add_embedder_options(p)
        if name == "calibrate":
            p.add_argument("--out", required=True)
        else:
            p.add_argument("--calibrator")
            p.add_argument("--max-wrong-auto", type=int, default=0)
        p.set_defaults(func=func)

    p = sub.add_parser("eval-events")
    p.add_argument("--truth", required=True)
    p.add_argument("--predicted", required=True)
    p.add_argument("--tolerance", type=float, default=3.0)
    p.add_argument("--max-wrong-auto-bills", type=int, default=0)
    p.set_defaults(func=cmd_eval_events)

    p = sub.add_parser("run")
    p.add_argument("--config", required=True)
    p.add_argument("--source", help="camera:0, a video file, or rtsp://...")
    p.add_argument("--source-env", help="read the source address from this environment variable")
    p.add_argument("--detector", required=True, help="the detector model (ONNX)")
    p.add_argument("--detector-sha256", required=True)
    p.add_argument("--classes", default="0=person,1=item")
    p.add_argument("--detector-layout", choices=("yolo", "xyxy"), default="yolo")
    p.add_argument("--detector-size", default="640x640")
    p.add_argument("--detector-score-min", type=float, default=0.25)
    p.add_argument("--gallery")
    p.add_argument("--gallery-sha256")
    p.add_argument("--calibrator")
    _add_embedder_options(p)
    p.add_argument("--server")
    p.add_argument("--key")
    p.add_argument("--dry-run", action="store_true", help="print events instead of sending")
    p.add_argument("--out", help="with --dry-run: write events to this file")
    p.add_argument("--max-fps", type=float)
    p.add_argument("--max-frames", type=int)
    p.set_defaults(func=cmd_run)
    return parser


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except EXPECTED_ERRORS as err:
        # the message names the problem; it never contains a stream password or a key
        print(f"Error: {redact_url(str(err))}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
