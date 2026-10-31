"""shelfledger-testkit: prepare and measure a trial on your own phone video and photos.

products     add / list the products you test with (each gets a fixed ID)
video-check  is a phone video usable?
grab-frame   save one picture from a video
zone-tool    make the page where you draw racks, trolley and lines on that picture
organize-photos   sort your photos into the folders the camera side reads
check-overlap     find photos that are in two sets (that would flatter the result)
truth-template / truth-build / truth-check   write down what really happened in a video
crop-video      cut the packet out of a video of one product
extract-frames  take still pictures out of a video, skipping ones that barely changed
look            show what the detector finds in a few moments of a video, with scores
overlay-trace   lay the zones and tracked boxes of a run over the video's pictures
crop-photos      cut the packets out of whole photos with the detector
eval-detector    measure a trained detector on labelled pictures
preview-labels   draw the boxes on the pictures to look at
add-person-class / check-dataset / split-dataset   prepare and check labelled pictures
label-videos    label pictures from videos by themselves (p-<product>.mp4), for a product detector
find-bad-crops  list (or move away) packet pictures that are tiny, narrow or blurred
prelabel-videos draw first-guess boxes (item, trolley, person) on pictures from any videos
make-product-notebook   write the Colab notebook that trains the detector on the products
make-yolo-notebook   write the Colab notebook that trains YOLO26 (packet, basket, person)
make-seg-notebook    write the Colab notebook that trains YOLO26 on outlined packets (5 classes)
make-notebook   write the Colab notebook that trains the detector
make-rfdetr-notebook   write the Colab notebook that trains the RF-DETR detector
make-embedder-notebook   write the Colab notebook that makes the recognition model
sha256       the fingerprint of a model file
"""

from __future__ import annotations

import argparse
import json
import sys
import webbrowser
from pathlib import Path

from shelfledger.testkit.common import KitError, write_text_atomic

EXPECTED = (KitError, OSError)


def _print(data) -> None:
    print(json.dumps(data, indent=2, sort_keys=True, default=str, ensure_ascii=False))


# ------------------------------------------------------------------------------ commands


def cmd_products(args) -> int:
    from shelfledger.testkit import products as pr

    path = Path(args.file)
    if args.action == "add":
        current = pr.load_products(path) if path.exists() else {}
        added = pr.add_products(current, args.names)
        if added:
            pr.save_products(path, current)
        _print({"added": added, "already_there": [n for n in args.names if n not in added]})
        return 0
    current = pr.load_products(path)
    for name, sku in current.items():
        print(f"{name}\t{sku}")
    return 0


def cmd_video_check(args) -> int:
    from shelfledger.testkit import video

    info = video.inspect_video(args.video)
    warnings = video.video_warnings(info)
    _print({**info.as_dict(), "advice": warnings, "usable": True})
    return 0


def cmd_grab_frame(args) -> int:
    from shelfledger.testkit import video

    width, height = video.grab_frame(args.video, args.at, args.out)
    _print({"saved": args.out, "width": width, "height": height})
    return 0


def cmd_zone_tool(args) -> int:
    from shelfledger.testkit import zonetool
    from shelfledger.testkit.products import load_products

    products = load_products(args.products) if args.products else {}
    path = zonetool.build_zone_tool(args.frame, args.out, products)
    if not products:
        print("Note: no products given, so no rack can be drawn. Add --products products.json.")
    print(f"Made {path}. Open it in a browser (double-click it).")
    if args.open:
        webbrowser.open(path.resolve().as_uri())
    return 0


def cmd_organize(args) -> int:
    from shelfledger.testkit.photos import organize_photos
    from shelfledger.testkit.products import load_products

    report = organize_photos(args.source, load_products(args.products), args.out)
    _print(report.as_dict())
    if report.unsupported:
        print(
            "\nSome photos are in a format the camera side cannot read (HEIC and similar). They "
            "were NOT copied. On the iPhone: Settings > Camera > Formats > Most Compatible, "
            "then take the photos again, or export them as JPEG.",
            file=sys.stderr,
        )
    return 0 if report.clean else 1


def cmd_check_overlap(args) -> int:
    from shelfledger.testkit.photos import find_shared_photos

    shared = find_shared_photos(args.a, args.b)
    _print({"photos_in_both": len(shared), "examples": shared[:10]})
    return 1 if shared else 0


def _truth_inputs(args):
    from shelfledger.testkit.products import load_products
    from shelfledger.vision.config import ConfigError, load_config

    products = load_products(args.products)
    try:
        config = load_config(args.config)
    except ConfigError as err:
        raise KitError(str(err)) from None
    return products, config


def cmd_truth_template(args) -> int:
    from shelfledger.testkit.truth import template_csv

    products, config = _truth_inputs(args)
    write_text_atomic(Path(args.out), template_csv(products, config), overwrite=args.force)
    print(f"Made {args.out}. Open it in Excel, remove the # from a row to use it, and fill it in.")
    return 0


def cmd_truth_build(args) -> int:
    from shelfledger.testkit import truth, video

    products, config = _truth_inputs(args)
    seconds = video.inspect_video(args.video).seconds if args.video else None
    try:
        text = Path(args.csv).read_text(encoding="utf-8-sig")
    except (OSError, UnicodeDecodeError):
        raise KitError(
            "The truth file cannot be read. Save it from Excel as CSV (UTF-8)."
        ) from None
    rows = truth.build_truth(text, products, config, video_seconds=seconds)
    truth.write_truth(rows, args.out)
    _print({"events": len(rows), "by_type": truth.summarize(args.out), "saved": args.out})
    return 0


def cmd_truth_check(args) -> int:
    from shelfledger.testkit import truth

    _print(truth.summarize(args.file))
    return 0


def cmd_check_dataset(args) -> int:
    from shelfledger.testkit import training

    try:
        report = training.check_dataset(args.folder, people_later=args.people_later)
    except training.TrainingDataError as err:
        raise KitError(str(err)) from None
    _print(report.as_dict())
    return 0 if report.ok else 1


def cmd_add_person_class(args) -> int:
    from shelfledger.testkit import training

    try:
        names = training.add_person_class(args.folder)
    except training.TrainingDataError as err:
        raise KitError(str(err)) from None
    _print({"classes": names, "note": "data.yaml updated; no label file was changed"})
    return 0


def cmd_preview_labels(args) -> int:
    from shelfledger.testkit import preview, training

    try:
        sheets = preview.make_sheets(args.folder, args.out)
    except training.TrainingDataError as err:
        raise KitError(str(err)) from None
    _print({"sheets": sheets, "folder": args.out})
    return 0


def _open_detector(args):
    """The detector the camera side would load, from the same options as `shelfledger-vision`."""
    from shelfledger.vision.detect import OnnxDetector
    from shelfledger.vision.embed import EmbedError

    classes: dict[int, str] = {}
    for part in args.classes.split(","):
        number, _, role = part.partition("=")
        if not number.strip().isdigit() or role.strip() not in (
            "person",
            "item",
            "trolley",
        ):
            raise KitError("--classes looks like '0=item,1=person,2=trolley'.")
        classes[int(number)] = role.strip()
    width, _, height = args.detector_size.partition("x")
    if not (width.isdigit() and height.isdigit()):
        raise KitError("--detector-size looks like 640x640.")
    try:
        return OnnxDetector(
            args.detector,
            sha256=args.detector_sha256,
            classes=classes,  # type: ignore[arg-type]
            layout=args.detector_layout,
            size=(int(width), int(height)),
            score_min=args.score_min,
            item_contain_max=args.contain,
        )
    except (EmbedError, OSError) as err:
        raise KitError(str(err)) from None


def cmd_label_videos(args) -> int:
    import argparse

    from shelfledger.testkit import autolabel
    from shelfledger.testkit.products import load_products
    from shelfledger.vision.cli import _detector
    from shelfledger.vision.embed import EmbedError

    products = load_products(args.products)
    ns = argparse.Namespace(
        detector=args.detector,
        detector_sha256=args.detector_sha256,
        classes=args.classes or (None if args.product_classes else "0=item,1=person,2=trolley"),
        product_classes=args.product_classes,
        products=args.products,
        detector_layout=args.detector_layout,
        detector_size=args.detector_size,
        detector_score_min=args.score_min,
        detector_contain=args.contain,
    )
    try:
        detector = _detector(ns)
    except (EmbedError, OSError) as err:
        raise KitError(str(err)) from None
    try:
        report = autolabel.label_videos(
            args.videos,
            args.out,
            products,
            detector,
            every=args.every,
            min_change=args.min_change,
            max_per_video=args.max_per_video,
            min_score=args.min_item_score,
            max_item_area=args.max_item_area,
        )
    except (EmbedError, OSError) as err:
        raise KitError(str(err)) from None
    _print(report)
    return 0


def cmd_prelabel_videos(args) -> int:
    import argparse

    from shelfledger.testkit import prelabel
    from shelfledger.vision.cli import _detector
    from shelfledger.vision.embed import EmbedError

    ns = argparse.Namespace(
        detector=args.detector,
        detector_sha256=args.detector_sha256,
        classes=args.classes,
        product_classes=None,
        products=None,
        detector_layout=args.detector_layout,
        detector_size=args.detector_size,
        detector_score_min=args.score_min,
        detector_contain=args.contain,
        gpu=args.gpu,
    )
    try:
        detector = _detector(ns)
        report = prelabel.prelabel_videos(
            args.videos,
            args.out,
            detector,
            pattern=args.pattern,
            every=args.every,
            min_change=args.min_change,
            max_per_video=args.max_per_video,
        )
    except (EmbedError, OSError) as err:
        raise KitError(str(err)) from None
    _print(report)
    return 0


def cmd_find_bad_crops(args) -> int:
    from shelfledger.testkit import badcrops

    report = badcrops.find_bad(
        args.folder,
        min_side=args.min_side,
        max_aspect=args.max_aspect,
        min_sharp=args.min_sharp,
        move_to=args.move_to,
    )
    if args.brief:
        report = {k: v for k, v in report.items() if k != "files"}
    _print(report)
    return 0


def cmd_make_product_notebook(args) -> int:
    from shelfledger.testkit import product_notebook

    path = product_notebook.write_notebook(args.out)
    print(f"Wrote {path}. Open it in Google Colab (see the first cell).")
    return 0


def cmd_make_seg_notebook(args) -> int:
    from shelfledger.testkit import seg_notebook

    path = seg_notebook.write_notebook(args.out)
    print(f"wrote {path}")
    return 0


def cmd_make_yolo_notebook(args) -> int:
    from shelfledger.testkit import yolo_notebook

    path = yolo_notebook.write_notebook(args.out)
    print(f"Wrote {path}. Open it in Google Colab (see the first cell).")
    return 0


def _add_detector_options(p) -> None:
    p.add_argument("--detector", required=True)
    p.add_argument("--detector-sha256", required=True)
    p.add_argument("--classes", default="0=item,1=person")
    p.add_argument("--detector-layout", default="yolo", choices=["yolo", "xyxy", "detr"])
    p.add_argument("--detector-size", default="640x640")
    p.add_argument("--score-min", type=float, default=0.25)
    p.add_argument("--contain", type=float, default=0.8, help="1.0 keeps boxes inside other boxes")


def cmd_eval_detector(args) -> int:
    from shelfledger.testkit import detector_eval, training
    from shelfledger.vision.embed import EmbedError

    detector = _open_detector(args)
    try:
        result = detector_eval.evaluate(
            args.folder,
            detector,
            splits=[s.strip() for s in args.splits.split(",") if s.strip()],
            preview_dir=args.preview,
        )
    except (training.TrainingDataError, EmbedError, OSError) as err:
        raise KitError(str(err)) from None
    result["score_min"] = args.score_min
    _print(result)
    return 0


def cmd_crop_video(args) -> int:
    from shelfledger.testkit import crops
    from shelfledger.testkit.products import find_product, load_products
    from shelfledger.vision.embed import EmbedError

    products = load_products(args.products)
    _name, sku = find_product(products, args.product)
    detector = _open_detector(args)
    try:
        result = crops.crop_video(
            args.video,
            args.out,
            sku,
            detector,
            every_seconds=args.every,
            min_score=args.min_score,
            margin=args.margin,
            start_fraction=args.start_fraction,
            end_fraction=args.end_fraction,
            max_crops=args.max_crops,
        )
    except (EmbedError, OSError) as err:
        raise KitError(str(err)) from None
    _print(result)
    return 0


def cmd_overlay_trace(args) -> int:
    from shelfledger.testkit import overlay
    from shelfledger.testkit.products import load_products

    names = {}
    if args.products:
        names = {str(sku): name for name, sku in load_products(args.products).items()}
    try:
        paths = overlay.make_overlay(
            args.video,
            args.config,
            args.trace,
            args.out,
            names=names,
            every=args.every,
            start=args.start,
            end=args.end,
        )
    except OSError as err:
        raise KitError(str(err)) from None
    _print({"sheets": len(paths), "folder": args.out, "first": paths[0].name})
    return 0


def cmd_look(args) -> int:
    from shelfledger.testkit import look
    from shelfledger.vision.embed import EmbedError

    detector = _open_detector(args)
    try:
        paths = look.look_at_video(args.video, detector, look.parse_times(args.at), args.out)
    except (EmbedError, OSError) as err:
        raise KitError(str(err)) from None
    _print({"sheets": len(paths), "folder": args.out, "first": paths[0].name})
    return 0


def cmd_extract_frames(args) -> int:
    from shelfledger.testkit import frames

    _print(
        frames.extract_frames(
            args.video,
            args.out,
            every_seconds=args.every,
            min_change=args.min_change,
            start=args.start,
            end=args.end,
            prefix=args.prefix,
            max_pictures=args.max,
        )
    )
    return 0


def cmd_crop_photos(args) -> int:
    from shelfledger.testkit import crops
    from shelfledger.vision.embed import EmbedError

    detector = _open_detector(args)
    try:
        result = crops.crop_photos(
            args.folder, args.out, detector, min_score=args.min_score, margin=args.margin
        )
    except (EmbedError, OSError) as err:
        raise KitError(str(err)) from None
    _print(result)
    return 0


def cmd_split_dataset(args) -> int:
    from shelfledger.testkit import training

    try:
        counts = training.split_dataset(args.source, args.dest, val_fraction=args.val_fraction)
    except training.TrainingDataError as err:
        raise KitError(str(err)) from None
    _print({"pictures": counts, "data_yaml": str(Path(args.dest) / "data.yaml")})
    return 0


def cmd_make_notebook(args) -> int:
    from shelfledger.testkit.notebook import write_notebook

    print(f"Made {write_notebook(args.out)}. Upload it to Google Colab (File > Upload notebook).")
    return 0


def cmd_make_rfdetr_notebook(args) -> int:
    from shelfledger.testkit.rfdetr_notebook import write_notebook

    print(f"Made {write_notebook(args.out)}. Upload it to Google Colab (File > Upload notebook).")
    return 0


def cmd_make_embedder_notebook(args) -> int:
    from shelfledger.testkit.embedder_notebook import write_notebook

    made = write_notebook(args.out, args.model)
    print(f"Made {made}. Upload it to Google Colab (File > Upload notebook).")
    return 0


def cmd_sha256(args) -> int:
    from shelfledger.testkit.training import sha256_file

    print(sha256_file(args.file))
    return 0


# ------------------------------------------------------------------------------- parser


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="shelfledger-testkit", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("products")
    p.add_argument("action", choices=("add", "list"))
    p.add_argument("names", nargs="*", help='with add: the product names, e.g. "Dairy Milk"')
    p.add_argument("--file", default="products.json")
    p.set_defaults(func=cmd_products)

    p = sub.add_parser("video-check")
    p.add_argument("video")
    p.set_defaults(func=cmd_video_check)

    p = sub.add_parser("grab-frame")
    p.add_argument("video")
    p.add_argument("--at", type=float, default=1.0, help="seconds into the video")
    p.add_argument("--out", default="frame.jpg")
    p.set_defaults(func=cmd_grab_frame)

    p = sub.add_parser("extract-frames")
    p.add_argument("video")
    p.add_argument("--out", required=True)
    p.add_argument("--every", type=float, default=0.5, help="seconds between pictures")
    p.add_argument(
        "--min-change", type=float, default=3.0, help="skip a picture that barely differs"
    )
    p.add_argument("--start", type=float, default=0.0)
    p.add_argument("--end", type=float)
    p.add_argument("--prefix", help="start of each file name (default: the video's name)")
    p.add_argument("--max", type=int, default=300)
    p.set_defaults(func=cmd_extract_frames)

    p = sub.add_parser("look")
    p.add_argument("video")
    p.add_argument("--at", required=True, help="seconds, like 20,21.5,22")
    p.add_argument("--out", required=True)
    _add_detector_options(p)
    p.set_defaults(func=cmd_look)

    p = sub.add_parser("label-videos")
    p.add_argument("--videos", default=".", help="folder with p-<product>.mp4 and p-basket.mp4")
    p.add_argument("--products", default="products.json")
    p.add_argument("--out", required=True, help="the dataset folder to write")
    p.add_argument("--every", type=float, default=0.4, help="seconds between pictures")
    p.add_argument("--min-change", type=float, default=3.0)
    p.add_argument("--max-per-video", type=int, default=400)
    p.add_argument("--min-item-score", type=float, default=0.5, help="weaker packets are skipped")
    p.add_argument("--max-item-area", type=float, default=0.25, help="bigger boxes are not packets")
    p.add_argument("--product-classes", help="second round: a detector that knows the products")
    p.add_argument("--detector", required=True)
    p.add_argument("--detector-sha256", required=True)
    p.add_argument("--classes", help="default 0=item,1=person,2=trolley")
    p.add_argument("--detector-layout", default="yolo", choices=["yolo", "xyxy", "detr"])
    p.add_argument("--detector-size", default="640x640")
    p.add_argument("--score-min", type=float, default=0.25)
    p.add_argument("--contain", type=float, default=0.8)
    p.set_defaults(func=cmd_label_videos)

    p = sub.add_parser("prelabel-videos")
    p.add_argument("--videos", default=".", help="the folder with the videos")
    p.add_argument("--pattern", default="*", help="which videos, like 'new-*.mp4'")
    p.add_argument("--out", required=True, help="a new folder for the pictures and boxes")
    p.add_argument("--every", type=float, default=0.5, help="seconds between pictures")
    p.add_argument("--min-change", type=float, default=3.0)
    p.add_argument("--max-per-video", type=int, default=300)
    p.add_argument("--detector", required=True)
    p.add_argument("--detector-sha256", required=True)
    p.add_argument("--classes", default="0=item,1=trolley,2=person")
    p.add_argument("--detector-layout", default="xyxy", choices=["yolo", "xyxy", "detr"])
    p.add_argument("--detector-size", default="640x640")
    p.add_argument("--score-min", type=float, default=0.25)
    p.add_argument("--contain", type=float, default=1.0)
    p.add_argument("--gpu", action="store_true", help="run the detector on the graphics card")
    p.set_defaults(func=cmd_prelabel_videos)

    p = sub.add_parser("find-bad-crops")
    p.add_argument("folder", help="a folder with packet pictures (product folders inside)")
    p.add_argument("--min-side", type=int, default=100, help="smaller than this is 'small'")
    p.add_argument("--max-aspect", type=float, default=2.2, help="longer than this is 'narrow'")
    p.add_argument("--min-sharp", type=float, default=400.0, help="below this is 'blurred'")
    p.add_argument("--move-to", help="move the flagged pictures here (never deletes)")
    p.add_argument("--brief", action="store_true", help="counts only, not every file")
    p.set_defaults(func=cmd_find_bad_crops)

    p = sub.add_parser("make-product-notebook")
    p.add_argument("--out", default="train-products.ipynb")
    p.set_defaults(func=cmd_make_product_notebook)

    p = sub.add_parser("make-seg-notebook")
    p.add_argument("--out", default="train-yolo26-seg.ipynb")
    p.set_defaults(func=cmd_make_seg_notebook)

    p = sub.add_parser("make-yolo-notebook")
    p.add_argument("--out", default="train-yolo26.ipynb")
    p.set_defaults(func=cmd_make_yolo_notebook)

    p = sub.add_parser("overlay-trace")
    p.add_argument("video")
    p.add_argument("--config", required=True)
    p.add_argument("--trace", required=True, help="trace.jsonl from run --trace-dir")
    p.add_argument("--products")
    p.add_argument("--out", required=True)
    p.add_argument("--every", type=float, default=1.0, help="seconds between pictures")
    p.add_argument("--start", type=float, default=0.0)
    p.add_argument("--end", type=float)
    p.set_defaults(func=cmd_overlay_trace)

    p = sub.add_parser("zone-tool")
    p.add_argument("--frame", required=True)
    p.add_argument("--products")
    p.add_argument("--out", default="zone-tool.html")
    p.add_argument("--open", action="store_true", help="open it in the browser now")
    p.set_defaults(func=cmd_zone_tool)

    p = sub.add_parser("organize-photos")
    p.add_argument("--from", dest="source", required=True, help="folders named after products")
    p.add_argument("--products", default="products.json")
    p.add_argument("--out", required=True, help="folders named after product IDs are made here")
    p.set_defaults(func=cmd_organize)

    p = sub.add_parser("check-overlap")
    p.add_argument("a")
    p.add_argument("b")
    p.set_defaults(func=cmd_check_overlap)

    p = sub.add_parser("truth-template")
    p.add_argument("--products", default="products.json")
    p.add_argument("--config", required=True)
    p.add_argument("--out", default="truth.csv")
    p.add_argument("--force", action="store_true", help="replace the file if it exists")
    p.set_defaults(func=cmd_truth_template)

    p = sub.add_parser("truth-build")
    p.add_argument("csv")
    p.add_argument("--products", default="products.json")
    p.add_argument("--config", required=True)
    p.add_argument("--video", help="the video: times after its end are refused")
    p.add_argument("--out", default="truth.jsonl")
    p.set_defaults(func=cmd_truth_build)

    p = sub.add_parser("truth-check")
    p.add_argument("file")
    p.set_defaults(func=cmd_truth_check)

    p = sub.add_parser("check-dataset")
    p.add_argument("folder")
    p.add_argument("--people-later", action="store_true")
    p.set_defaults(func=cmd_check_dataset)

    p = sub.add_parser("add-person-class")
    p.add_argument("folder")
    p.set_defaults(func=cmd_add_person_class)

    p = sub.add_parser("preview-labels")
    p.add_argument("folder")
    p.add_argument("--out", default="label-preview")
    p.set_defaults(func=cmd_preview_labels)

    p = sub.add_parser("crop-video")
    p.add_argument("video")
    p.add_argument("--product", required=True)
    p.add_argument("--products", default="products.json")
    p.add_argument("--out", required=True)
    _add_detector_options(p)
    p.add_argument("--every", type=float, default=0.4, help="seconds between the frames used")
    p.add_argument("--min-score", type=float, default=0.5)
    p.add_argument("--margin", type=float, default=0.03)
    p.add_argument("--start-fraction", type=float, default=0.0)
    p.add_argument("--end-fraction", type=float, default=1.0)
    p.add_argument("--max-crops", type=int, default=300)
    p.set_defaults(func=cmd_crop_video)

    p = sub.add_parser("eval-detector")
    p.add_argument("folder")
    _add_detector_options(p)
    p.add_argument("--splits", default="valid,test")
    p.add_argument("--preview", help="a folder to write found-1.jpg ... (red = found)")
    p.set_defaults(func=cmd_eval_detector)

    p = sub.add_parser("crop-photos")
    p.add_argument("folder")
    p.add_argument("--out", required=True)
    _add_detector_options(p)
    p.add_argument("--min-score", type=float, default=0.4)
    p.add_argument("--margin", type=float, default=0.03)
    p.set_defaults(func=cmd_crop_photos)

    p = sub.add_parser("split-dataset")
    p.add_argument("source")
    p.add_argument("dest")
    p.add_argument("--val-fraction", type=float, default=0.2)
    p.set_defaults(func=cmd_split_dataset)

    p = sub.add_parser("make-notebook")
    p.add_argument("--out", default="train-detector.ipynb")
    p.set_defaults(func=cmd_make_notebook)

    p = sub.add_parser("make-rfdetr-notebook")
    p.add_argument("--out", default="train-rfdetr.ipynb")
    p.set_defaults(func=cmd_make_rfdetr_notebook)

    p = sub.add_parser("make-embedder-notebook")
    p.add_argument("--out", default="export-embedder.ipynb")
    p.add_argument("--model", choices=["resnet50", "dinov2", "dinov2-base"], default="resnet50")
    p.set_defaults(func=cmd_make_embedder_notebook)

    p = sub.add_parser("sha256")
    p.add_argument("file")
    p.set_defaults(func=cmd_sha256)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        import cv2  # noqa: F401
        import numpy  # noqa: F401
    except ImportError:
        print(
            'Error: the camera extras are missing. Run: pip install -e ".[vision]"', file=sys.stderr
        )
        return 2
    try:
        return args.func(args)
    except EXPECTED as err:
        print(f"Error: {err}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
