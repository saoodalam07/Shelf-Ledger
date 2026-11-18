"""shelfledger-vision: set up, measure and run a camera.

keygen            make this camera's signing key (the public half is registered by an admin)
check-config      check a camera settings file
enroll            build the product gallery from labelled photos
calibrate         learn honest confidence from labelled photos
eval-recognition  measure product recognition on photos the gallery has not seen
show-wrong        copy the wrongly named photos into folders, to look at them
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
from shelfledger.vision import augment, evalkit
from shelfledger.vision.calibrate import CalibrationError, Calibrator
from shelfledger.vision.checks import (
    Check,
    CheckError,
    LookCheck,
    TextCheck,
    product_words,
    rapid_reader,
)
from shelfledger.vision.config import ConfigError, load_config
from shelfledger.vision.detect import Detector, OnnxDetector
from shelfledger.vision.embed import ColorGridEmbedder, Embedder, EmbedError, OnnxEmbedder
from shelfledger.vision.events import OutEvent
from shelfledger.vision.gallery import Gallery, GalleryError
from shelfledger.vision.gemini_embed import GeminiEmbedder
from shelfledger.vision.liveview import LiveView, PriceError, load_prices
from shelfledger.vision.pipeline import Pipeline, TrackIds, crop_recognizer, detection_names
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
    PriceError,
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
    timing: Counter[str] | None = None,
) -> Counter[str]:
    """Pictures in, events out. A damaged frame is skipped; a detector that keeps failing stops
    the run loudly instead of watching nothing while looking healthy."""
    stats = Counter() if stats is None else stats  # a caller may keep it even if we raise
    timing = Counter() if timing is None else timing
    first: datetime | None = None
    bad_run = 0
    n = -1
    asked = time.perf_counter()
    for frame in frames:  # the wait for the next picture (camera, video, window) is `wait`
        timing["wait"] += int((time.perf_counter() - asked) * 1e6)
        n += 1
        if max_frames is not None and n >= max_frames:
            break
        if frame.image is None:
            asked = time.perf_counter()
            continue
        first = first or frame.ts
        try:
            t0 = time.perf_counter()
            detections = detector.detect(frame.image)
            timing["detector"] += int((time.perf_counter() - t0) * 1e6)
        except EmbedError:
            stats["bad_frames"] += 1
            bad_run += 1
            if bad_run >= max_bad_frames_in_a_row:
                raise
            asked = time.perf_counter()
            continue
        bad_run = 0
        stats["frames"] += 1
        t1 = time.perf_counter()
        for event in pipeline.process(frame.ts, detections, frame.image):
            stats[f"event_{event.type}"] += 1
            emit(event, (frame.ts - first).total_seconds())
        timing["pipeline"] += int((time.perf_counter() - t1) * 1e6)
        asked = time.perf_counter()
    if first is not None:
        for event in pipeline.flush():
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
    if getattr(args, "gemini", False):
        if getattr(args, "onnx_model", None):
            raise EmbedError("Use --gemini or --onnx-model, not both.")
        # while running, a failed call must leave the packet unnamed; building a gallery must stop
        return GeminiEmbedder(dim=args.gemini_dim, fail_soft=getattr(args, "command", "") == "run")
    if getattr(args, "onnx_model", None):
        if not args.onnx_sha256:
            raise EmbedError("--onnx-sha256 is required with --onnx-model.")
        return OnnxEmbedder(
            args.onnx_model,
            sha256=args.onnx_sha256,
            size=args.onnx_size,
            pad_square=getattr(args, "pad_square", False),
            gpu=getattr(args, "gpu", False),
        )
    return ColorGridEmbedder()


def _add_embedder_options(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--gemini",
        action="store_true",
        help="name packets with Gemini Embedding 2 (internet and a GEMINI_API_KEY are needed; "
        "use the same setting for enroll, calibrate, eval-recognition and run)",
    )
    p.add_argument("--gemini-dim", type=int, default=768, help="size of the Gemini vector")
    p.add_argument("--onnx-model", help="an image-embedding model (ONNX); default: built-in")
    p.add_argument("--onnx-sha256", help="the SHA-256 of that model file")
    p.add_argument("--onnx-size", type=int, default=224)
    p.add_argument(
        "--pad-square",
        action="store_true",
        help="keep a packet's proportions (grey padding) instead of stretching it to a square; "
        "use the same setting for enroll, calibrate, eval-recognition and run",
    )


def _detector(args) -> Detector:
    classes: dict[int, str] = {}
    products: dict[int, UUID] = {}
    product_text = getattr(args, "product_classes", None)
    if product_text:
        from shelfledger.testkit.products import load_products, slug

        if not getattr(args, "products", None):
            raise EmbedError("--product-classes needs --products products.json (to find the IDs).")
        by_slug = {slug(name): sku for name, sku in load_products(args.products).items()}
        for part in product_text.split(","):
            number, _, name = part.partition("=")
            if not number.strip().isdigit() or slug(name) not in by_slug:
                raise EmbedError(
                    "--product-classes looks like '0=nimcos-salty-sticks,1=chocolatto' and every "
                    "name must be a product in products.json."
                )
            if int(number) in classes:
                raise EmbedError("A class number is used twice.")
            classes[int(number)] = "item"
            products[int(number)] = by_slug[slug(name)]
    text = args.classes if args.classes else ("" if products else "0=person,1=item")
    for part in filter(None, text.split(",")):
        number, _, role = part.partition("=")
        if not number.strip().isdigit() or role.strip() not in ("person", "item", "trolley"):
            raise EmbedError("--classes looks like '0=person,1=item' (and 2=trolley if trained).")
        if int(number) in classes:
            raise EmbedError("A class number is used twice.")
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
        item_contain_max=getattr(args, "detector_contain", 0.8),
        products=products or None,
        name_min_score=getattr(args, "detector_name_min", 0.0),
        gpu=getattr(args, "gpu", False),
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
        if args.augment:
            extra = [
                copy
                for n, im in enumerate(images)
                for copy in augment.augmented(im, args.augment, args.seed * 100_003 + n)
            ]
            gallery.add(sku, embedder.embed(extra))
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
            "augmented_copies_per_picture": args.augment,
        }
    )
    return 0


def _helpers(args, gallery: Gallery) -> list[Check]:
    """The second opinions that run with the main recogniser. Each one that cannot work here (a
    missing library, too few pictures) is left out with a note, never an error."""
    if getattr(args, "command", "") != "run" or getattr(args, "no_helpers", False):
        return []
    found: list[Check] = []
    try:
        vectors, skus = gallery.exemplars()
        found.append(LookCheck.train(vectors, skus))
        log.info("helper on: a second recogniser trained on the gallery (%d pictures)", len(skus))
    except CheckError as err:
        log.warning("helper off (second recogniser): %s", err)
    if getattr(args, "products", None):
        try:
            from shelfledger.testkit.products import load_products

            names = {sku: name for name, sku in load_products(args.products).items()}
            found.append(TextCheck(rapid_reader(), product_words(names), every=args.ocr_every))
            log.info("helper on: reading the words printed on the packets")
        except CheckError as err:
            log.warning("helper off (printed words): %s", err)
    return found


def _recognizer(args) -> Recognizer:
    embedder = _embedder(args)
    gallery = Gallery.load(args.gallery, sha256=args.gallery_sha256, embedder_name=embedder.name)
    return Recognizer(embedder, gallery, checks=_helpers(args, gallery))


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


def cmd_show_wrong(args) -> int:
    """Copies every wrongly named photo into folders like `Chocolatto_named_Sooper`, so the
    pictures can be looked at. Single photos, no voting: the strictest view."""
    import shutil

    from shelfledger.testkit.products import load_products

    recognizer = _recognizer(args)
    names: dict[UUID, str] = {}
    if args.products:
        names = {sku: name for name, sku in load_products(args.products).items()}

    def label(sku: UUID) -> str:
        text = names.get(sku, str(sku)[:8])
        return "".join(c if c.isalnum() else "_" for c in text)[:40]

    wrong, totals = evalkit.wrong_photos(Path(args.photos), recognizer)
    out = Path(args.out)
    for item in wrong:
        folder = out / f"{label(item['truth'])}_named_{label(item['guess'])}"
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(item["path"], folder / item["path"].name)
    summary = []
    for sku, total in totals.items():
        mine = [w for w in wrong if w["truth"] == sku]
        summary.append(
            {
                "product": label(sku),
                "photos": total,
                "named_wrong": len(mine),
                "named_as": dict(Counter(label(w["guess"]) for w in mine)),
            }
        )
    _print({"folder": str(out), "per_product": summary})
    return 0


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


def _start_trace(pipeline: Pipeline, folder: str):
    """Diagnostics for a dry run: what each tracked item looked like and what it was named."""
    import cv2

    root = Path(folder)
    root.mkdir(parents=True, exist_ok=True)
    f = open(root / "trace.jsonl", "w", encoding="utf-8")  # noqa: SIM115
    seen: Counter[int] = Counter()

    def trace(kind: str, info: dict) -> None:
        crop = info.pop("crop", None)
        if kind == "vote":
            n = seen[info["track"]]
            seen[info["track"]] += 1
            if crop is not None and (n < 3 or n % 6 == 0) and n < 120:
                d = root / f"track-{info['track']}"
                d.mkdir(exist_ok=True)
                name = f"t{info['t']:07.2f}-{n}.jpg"
                cv2.imwrite(str(d / name), crop)
                info["crop"] = f"track-{info['track']}/{name}"
        f.write(json.dumps({"kind": kind, **info}) + "\n")

    pipeline.trace = trace
    return f


def _with_auto_trolleys(cfg, count: int):
    """The camera's own trolley openings are replaced by `count` free places for baskets. The
    racks are dropped too: a basket may be put anywhere, also on top of where a rack was
    drawn, and a packet in a basket must never count as being on a rack."""
    from shelfledger.vision.config import TrolleyZone

    whole_picture = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    places = [TrolleyZone(trolley_no=n, polygon=whole_picture) for n in range(1, count + 1)]
    return cfg.model_copy(update={"trolleys": places, "lanes": []})


def _with_naming_frames(cfg, frames: int):
    """Name a packet from fewer pictures, so the answer comes sooner (and, with an online
    recognition model, fewer calls are made). The packet is still looked at again now and then."""
    tuning = cfg.tuning.model_copy(
        update={"add_settle_frames": frames, "max_vote_frames": max(frames + 4, 8)}
    )
    return cfg.model_copy(update={"tuning": tuning})


def _with_max_crowding(cfg, limit: float):
    return cfg.model_copy(update={"tuning": cfg.tuning.model_copy(update={"max_crowding": limit})})


def _with_min_sharpness(cfg, limit: float):
    """Blurred pictures of a packet are not used to name it (see Tuning.min_sharpness)."""
    tuning = cfg.tuning.model_copy(update={"min_sharpness": limit})
    return cfg.model_copy(update={"tuning": tuning})


def _in_real_time(frames: Iterable[TimedFrame]):
    """The same pictures, each handed over when its own moment in the video has come. A camera
    already works like this; a video file would otherwise run past before naming answers return."""
    began = time.perf_counter()
    first: datetime | None = None
    for frame in frames:
        first = frame.ts if first is None else first
        wait = began + (frame.ts - first).total_seconds() - time.perf_counter()
        if wait > 0:
            time.sleep(min(wait, 1.0))
        yield frame


def _shown(frames: Iterable[TimedFrame], view: LiveView, stop: threading.Event):
    """The same pictures; each one is drawn (with what was decided about it) once it was dealt
    with. Pressing q or closing the window asks the run to finish."""
    for frame in frames:
        if not view.show():
            stop.set()
            return
        view.begin(frame.image)
        yield frame
    view.show()


def _make_view(args) -> LiveView:
    from shelfledger.testkit.products import load_products

    names: dict[str, str] = {}
    prices: dict[str, float] = {}
    if args.products:
        for name, sku in load_products(args.products).items():
            names[str(sku)] = name
    if args.prices:
        for name, price in load_prices(args.prices).items():
            for sku, shown in names.items():
                if shown.casefold() == name:
                    prices[sku] = price
    return LiveView(names, prices)


def _time_report(timing: Counter[str], inside: Counter[str], frames: int) -> dict:
    """Milliseconds per picture for each part, so a slow run can be traced to its cause. `pipeline`
    includes the naming work listed under `inside_pipeline`."""
    n = max(frames, 1)
    out: dict = {f"{k}_ms_per_frame": round(v / 1000 / n, 1) for k, v in sorted(timing.items())}
    out["inside_pipeline"] = {
        (f"{k}_ms_per_frame" if k != "embed_calls" else k): (
            round(v / 1000 / n, 1) if k != "embed_calls" else v
        )
        for k, v in sorted(inside.items())
    }
    return out


def cmd_run(args) -> int:
    cfg = load_config(args.config)
    spec = SourceSpec.parse(_source_text(args))
    detector = _detector(args)
    recognize = None
    recognizer: Recognizer | None = None
    calibrator = Calibrator.load(args.calibrator) if args.calibrator else None
    if args.product_classes:
        recognize = detection_names  # the detector itself says which product it is
        if args.gallery:
            log.warning("--gallery is ignored: the detector names the products")
    elif args.gallery:
        recognizer = _recognizer(args)
        recognize = crop_recognizer(recognizer)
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

    import os as _os

    if _os.environ.get("SHELFLEDGER_THIEF"):  # thief_guard: racks stay, no whole-picture basket
        args.auto_trolley = 0
        print("[thief mode] racks kept, no auto basket", flush=True)
    if args.auto_trolley:
        cfg = _with_auto_trolleys(cfg, args.auto_trolley)
    if args.naming_frames:
        cfg = _with_naming_frames(cfg, args.naming_frames)
    if args.warmup_s is not None:
        cfg = cfg.model_copy(
            update={"tuning": cfg.tuning.model_copy(update={"warmup_s": args.warmup_s})}
        )
    if not args.product_classes:  # the detector names from the whole picture: no crop to protect
        if args.min_sharpness:
            cfg = _with_min_sharpness(cfg, args.min_sharpness)
        if args.max_crowding:
            cfg = _with_max_crowding(cfg, args.max_crowding)
    pipeline = Pipeline(
        cfg,
        ids=ids,
        recognize=recognize,
        calibrator=calibrator,
        auto_trolley=bool(args.auto_trolley),
        background_naming=args.background_naming,
    )
    trace_file = None
    if args.trace_dir:
        trace_file = _start_trace(pipeline, args.trace_dir)
    source = CaptureSource(spec, max_fps=args.max_fps)
    stop_requested = threading.Event()
    view = None
    frames_in: Iterable[TimedFrame] = source
    if args.background_naming:
        frames_in = _in_real_time(source)  # answers arrive later, so the video must not race ahead
    if args.show:
        view = _make_view(args)
        base_trace = pipeline.trace
        plain_emit = emit

        def trace_shown(kind: str, info: dict) -> None:
            view.on_trace(kind, info)
            if base_trace is not None:
                base_trace(kind, info)

        def emit_shown(event: OutEvent, t: float) -> None:
            view.on_event(event)
            plain_emit(event, t)

        emit = emit_shown
        pipeline.trace = trace_shown
        frames_in = _shown(frames_in, view, stop_requested)
    exit_code = 0
    stats: Counter[str] = Counter()
    timing: Counter[str] = Counter()
    log.info("watching %s", spec.label())
    try:
        with _StopSignals(stop_requested):
            process_stream(
                _until_stopped(frames_in, stop_requested),
                detector,
                pipeline,
                emit,
                max_frames=args.max_frames,
                stats=stats,
                timing=timing,
            )
        if view is not None and not stop_requested.is_set():
            view.hold(4.0)
    except KeyboardInterrupt:
        stop_requested.set()
    except EmbedError as err:
        print(f"Error: {redact_url(str(err))}", file=sys.stderr)
        exit_code = EXIT_DETECTOR_FAILED
    finally:
        source.close()
        pipeline.close()
        if view is not None:
            view.close()
        stop.set()
        if pump is not None:
            pump.join(timeout=10)
        if out_file is not None:
            out_file.close()
        if trace_file is not None:
            trace_file.close()
    if exit_code == 0 and not stop_requested.is_set():
        if spec.kind != "file" and args.max_frames is None:
            log.error("the live source stopped giving pictures")
            exit_code = EXIT_SOURCE_LOST
    if stop_requested.is_set():
        log.info("stop requested: finished cleanly")
    summary = dict(stats)
    summary["pipeline"] = dict(pipeline.stats)
    summary["where_the_time_went"] = _time_report(
        timing, recognizer.timing if recognizer is not None else Counter(), stats["frames"]
    )
    if recognizer is not None and recognizer.stats:
        summary["helpers"] = dict(recognizer.stats)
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
    p.add_argument(
        "--augment",
        type=int,
        default=0,
        choices=range(0, 33),
        metavar="0-32",
        help="also enrol this many altered copies of every picture (smaller, tilted, lighter or "
        "darker), so packets seen from far away on a shelf are still matched",
    )
    p.add_argument("--seed", type=int, default=0)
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

    p = sub.add_parser("show-wrong")
    p.add_argument("--gallery", required=True)
    p.add_argument("--gallery-sha256")
    p.add_argument("--photos", required=True)
    p.add_argument("--out", required=True, help="a new folder for the wrongly named pictures")
    p.add_argument("--products", help="products.json, to put product names on the folders")
    _add_embedder_options(p)
    p.set_defaults(func=cmd_show_wrong)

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
    p.add_argument(
        "--classes",
        help="class number=role, like '0=person,1=item,2=trolley' (default 0=person,1=item)",
    )
    p.add_argument(
        "--product-classes",
        help="a detector trained on the products: '0=nimcos-salty-sticks,1=chocolatto,...'. "
        "Each item then carries its product's name straight from the detector, and the "
        "gallery is not needed. Needs --products.",
    )
    p.add_argument(
        "--gpu",
        action="store_true",
        help="run the models on the graphics card (NVIDIA CUDA, or DirectML); falls back to the "
        "processor with a warning when the card cannot be used",
    )
    p.add_argument(
        "--naming-frames",
        type=int,
        default=0,
        choices=range(0, 41),
        metavar="0-40",
        help="name a packet from this many pictures (default: the settings file's value)",
    )
    p.add_argument(
        "--min-sharpness",
        type=float,
        default=0.0,
        help="blurred pictures of a packet (sharpness below this) are not used to name it; "
        "0 = off. A sharp packet scores about 100 to 300 and a badly blurred one under 50",
    )
    p.add_argument(
        "--max-crowding",
        type=float,
        default=0.35,
        help="a picture in which other packets cover more than this share of the packet is not "
        "used to name it (0 = off)",
    )
    p.add_argument(
        "--no-helpers",
        action="store_true",
        help="switch off the helpers that give a second opinion (printed words, a second "
        "recogniser); with them off the packet is named from the gallery alone",
    )
    p.add_argument(
        "--warmup-s",
        type=float,
        default=None,
        help="seconds at the start in which nothing is billed (what is already in a basket is "
        "taken as having been there); the camera's own setting is used when this is not given",
    )
    p.add_argument(
        "--background-naming",
        type=int,
        default=0,
        metavar="N",
        help="name packets in N helper threads beside the video, so the picture never waits for "
        "an answer (0 = wait for each answer). 3 is a good start",
    )
    p.add_argument(
        "--ocr-every",
        type=int,
        default=3,
        help="read the printed words on every Nth picture (reading takes time)",
    )
    p.add_argument("--detector-layout", choices=("yolo", "xyxy", "detr"), default="yolo")
    p.add_argument("--detector-size", default="640x640")
    p.add_argument("--detector-score-min", type=float, default=0.25)
    p.add_argument(
        "--detector-name-min",
        type=float,
        default=0.6,
        help="with --product-classes: the detector names a packet only when its score is at least "
        "this; below it the packet stays unnamed (an unknown item)",
    )
    p.add_argument(
        "--detector-contain",
        type=float,
        default=0.8,
        help="drop an item box when more than this share of it lies inside a better box (a second "
        "box on part of the same packet); 1.0 turns the rule off",
    )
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
    p.add_argument("--trace-dir", help="diagnostics: write each item's guesses and crops here")
    p.add_argument(
        "--show",
        action="store_true",
        help="open a window with the names on the packets and the cart with prices",
    )
    p.add_argument(
        "--products",
        help="products.json: with --show, to write names instead of IDs; with "
        "--product-classes, to find each product's ID",
    )
    p.add_argument(
        "--auto-trolley",
        type=int,
        default=0,
        choices=range(0, 4),
        metavar="0-3",
        help="find baskets anywhere in the picture (this many at most) instead of using "
        "hand-drawn trolley openings; needs a detector trained on baskets",
    )
    p.add_argument("--prices", help='with --show: prices.json, {"Product name": 120, ...}')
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
