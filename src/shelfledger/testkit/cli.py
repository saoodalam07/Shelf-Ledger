"""shelfledger-testkit: prepare and measure a trial on your own phone video and photos.

products     add / list the products you test with (each gets a fixed ID)
video-check  is a phone video usable?
grab-frame   save one picture from a video
zone-tool    make the page where you draw racks, trolley and lines on that picture
organize-photos   sort your photos into the folders the camera side reads
check-overlap     find photos that are in two sets (that would flatter the result)
truth-template / truth-build / truth-check   write down what really happened in a video
check-dataset / split-dataset   check or prepare labelled pictures for training the detector
make-notebook   write the Colab notebook that trains the detector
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
        report = training.check_dataset(args.folder)
    except training.TrainingDataError as err:
        raise KitError(str(err)) from None
    _print(report.as_dict())
    return 0 if report.ok else 1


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
    p.set_defaults(func=cmd_check_dataset)

    p = sub.add_parser("split-dataset")
    p.add_argument("source")
    p.add_argument("dest")
    p.add_argument("--val-fraction", type=float, default=0.2)
    p.set_defaults(func=cmd_split_dataset)

    p = sub.add_parser("make-notebook")
    p.add_argument("--out", default="train-detector.ipynb")
    p.set_defaults(func=cmd_make_notebook)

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
