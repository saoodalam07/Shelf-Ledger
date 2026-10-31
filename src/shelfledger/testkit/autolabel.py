"""Label pictures from videos by themselves, to train a detector that names the products.

Hand-drawing boxes on thousands of pictures is the slow part of training a detector. Here the
name comes from the video: a video that shows only one product (`p-sooper.mp4`) labels every box
of a packet in it as that product. The detector that is already trained finds the box. Rules
keep the labels honest: a picture is used only when it is clear (exactly one packet, no basket
mistaken for a packet) and anything doubtful is thrown away rather than guessed.

Video names (the product part is the product's short name, see `products.json`):

  p-<product>.mp4   one product alone in view (in hand, on the table, going into the basket)
  p-basket.mp4      only the empty basket, moved around
  p-mix*.mp4        several products; labelled only by a detector that already knows the
                    products (a second round), otherwise left out

The last fifth of each video (in time) goes to checking, never to training, so the check is on
moments the model has not seen.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

import cv2
import numpy as np

from shelfledger.testkit.common import KitError, write_text_atomic
from shelfledger.testkit.products import slug
from shelfledger.vision.types import Box, Detection

VIDEO_SUFFIXES = {".mp4", ".mov", ".m4v", ".avi", ".mkv"}
_NAME = re.compile(r"^p-(?P<what>[a-z0-9]+(?:-[a-z0-9]+)*)$")
MIN_SCORE = 0.5
MAX_ITEM_AREA = 0.25  # a packet filling a quarter of the picture is something else (the basket)
BASKET_OVERLAP = 0.5
MIN_BASKET_AREA = 0.02
MIX_MIN_PROB = 0.7
VAL_FRACTION = 0.2


@dataclass(frozen=True)
class VideoJob:
    path: Path
    kind: str  # "product" | "basket" | "mix"
    product: str | None  # the product's short name, for kind "product"


def find_videos(folder: str | Path, product_slugs: set[str]) -> tuple[list[VideoJob], list[str]]:
    """The videos named the way this tool reads them, and the names it left out."""
    base = Path(folder)
    if not base.is_dir():
        raise KitError("The videos folder was not found.")
    jobs: list[VideoJob] = []
    left_out: list[str] = []
    for p in sorted(base.iterdir()):
        if not p.is_file() or p.suffix.lower() not in VIDEO_SUFFIXES:
            continue
        m = _NAME.match(p.stem.lower())
        if not m:
            continue
        what = m["what"]
        if what == "basket":
            jobs.append(VideoJob(p, "basket", None))
        elif what.startswith("mix"):
            jobs.append(VideoJob(p, "mix", None))
        elif what in product_slugs:
            jobs.append(VideoJob(p, "product", what))
        else:
            left_out.append(f"{p.name} (no product called '{what}' in products.json)")
    return jobs, left_out


# --------------------------------------------------------------------------------- the basket


def basket_by_colour(frame: np.ndarray) -> Box | None:
    """The box around the biggest orange thing in the picture, or None. Used for the basket
    video and when the detector cannot see the basket: this basket is orange and nothing else on
    the table is."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (5, 140, 120), (22, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n <= 1:
        return None
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h, _ = (int(v) for v in stats[best])
    H, W = frame.shape[:2]
    if w * h < MIN_BASKET_AREA * W * H:
        return None
    return Box(x / W, y / H, (x + w) / W, (y + h) / H)


def _best(dets: list[Detection], role: str, min_score: float = MIN_SCORE) -> Detection | None:
    pool = [d for d in dets if d.role == role and d.score >= min_score]
    return max(pool, key=lambda d: d.score) if pool else None


def basket_box(dets: list[Detection], frame: np.ndarray, *, prefer_colour: bool) -> Box | None:
    colour = basket_by_colour(frame)
    seen = _best(dets, "trolley")
    if prefer_colour:
        return colour or (seen.box if seen else None)
    return seen.box if seen else colour


# --------------------------------------------------------------------------------- one picture

Label = tuple[str, Box]


def label_picture(
    job: VideoJob,
    dets: list[Detection],
    frame: np.ndarray,
    *,
    min_score: float = MIN_SCORE,
    max_item_area: float = MAX_ITEM_AREA,
) -> tuple[list[Label] | None, str]:
    """The boxes for one picture, or (None, why it was thrown away)."""
    basket = basket_box(dets, frame, prefer_colour=job.kind == "basket")
    labels: list[Label] = []
    if basket is not None:
        labels.append(("trolley", basket))
    if job.kind == "basket":
        if basket is None:
            return None, "no basket found"
    else:
        every = [d for d in dets if d.role == "item"]
        weak = sum(1 for d in every if d.score < min_score)
        items = [d for d in every if d.score >= min_score]
        too_big = sum(1 for d in items if d.box.area > max_item_area)
        items = [d for d in items if d.box.area <= max_item_area]
        on_basket = 0
        if basket is not None:
            kept = [
                d
                for d in items
                if d.box.iou(basket) < BASKET_OVERLAP and basket.fraction_inside(d.box) < 0.8
            ]
            on_basket, items = len(items) - len(kept), kept
        if job.kind == "product":
            if len(items) != 1:
                extra = [
                    f"{n} {what}"
                    for n, what in (
                        (weak, "weak"),
                        (too_big, "too big"),
                        (on_basket, "on the basket"),
                    )
                    if n
                ]
                return None, f"{len(items)} packets in view" + (
                    f" ({', '.join(extra)} left out)" if extra else ""
                )
            labels.append((job.product or "", items[0].box))
        else:  # mix: the detector must already know the products
            for d in items:
                if not d.named or d.named[0][1] < MIX_MIN_PROB:
                    return None, "a packet could not be named"
            for d in items:
                labels.append((str(d.named[0][0]), d.box))
            if not items:
                return None, "no packets"
    for d in dets:
        if d.role == "person" and d.score >= MIN_SCORE:
            labels.append(("person", d.box))
    return labels, ""


def _yolo_line(klass: int, box: Box) -> str:
    b = box.clipped()
    return f"{klass} {(b.x1 + b.x2) / 2:.6f} {(b.y1 + b.y2) / 2:.6f} {b.w:.6f} {b.h:.6f}"


# -------------------------------------------------------------------------------- the dataset


def _small(frame: np.ndarray) -> np.ndarray:
    return cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (64, 36)).astype(np.float32)


def label_videos(
    folder: str | Path,
    out: str | Path,
    products: dict[str, UUID],
    detector,
    *,
    every: float = 0.4,
    min_change: float = 3.0,
    max_per_video: int = 400,
    min_score: float = MIN_SCORE,
    max_item_area: float = MAX_ITEM_AREA,
) -> dict:
    """Read the videos, label what is clear, write a YOLO dataset (train/valid, data.yaml).

    `products` is products.json (name -> ID). Returns a report: what was kept and thrown away
    per video, and the boxes per class."""
    if not 0.05 <= every <= 10:
        raise KitError("--every must be between 0.05 and 10 seconds.")
    if not 1 <= max_per_video <= 5000:
        raise KitError("--max-per-video must be between 1 and 5000.")
    names_by_slug = {slug(n): n for n in products}
    jobs, left_out = find_videos(folder, set(names_by_slug))
    if not jobs:
        raise KitError("No videos named like p-<product>.mp4 (and p-basket.mp4) were found.")
    used = sorted(
        {j.product for j in jobs if j.product}, key=lambda s: list(names_by_slug).index(s)
    )
    if not used:
        raise KitError("There is no video of a single product (p-<product>.mp4).")
    classes = [*used, "trolley", "person"]
    index = {n: i for i, n in enumerate(classes)}
    root = Path(out)
    for split in ("train", "valid"):
        (root / split / "images").mkdir(parents=True, exist_ok=True)
        (root / split / "labels").mkdir(parents=True, exist_ok=True)
    report: dict = {"classes": classes, "videos": {}, "boxes": Counter(), "left_out": left_out}
    sheet_items: list[tuple[np.ndarray, list[Label]]] = []
    for job in jobs:
        kept = _read_video(
            job, detector, every, min_change, max_per_video, min_score, max_item_area
        )
        got = report["videos"].setdefault(
            job.path.name, {"kind": job.kind, "kept": 0, "thrown_away": Counter()}
        )
        got["thrown_away"].update(kept["thrown"])
        pictures = kept["pictures"]
        if job.kind == "mix":
            pictures = [  # a mix product comes back as an ID: turn it into its class name
                (ms, f, _mix_names(lab, products)) for ms, f, lab in pictures
            ]
        cut = max(1, math.floor(len(pictures) * (1 - VAL_FRACTION))) if pictures else 0
        for n, (ms, frame, labels) in enumerate(pictures):
            labels = [(c, b) for c, b in labels if c in index]
            if not any(c in used for c, _ in labels) and job.kind != "basket":
                continue
            split = "train" if n < cut or len(pictures) < 2 else "valid"
            stem = f"{job.path.stem.lower()}-{ms:07d}"
            cv2.imwrite(
                str(root / split / "images" / f"{stem}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 92]
            )
            text = "\n".join(_yolo_line(index[c], b) for c, b in labels) + "\n"
            (root / split / "labels" / f"{stem}.txt").write_text(text, encoding="utf-8")
            got["kept"] += 1
            for c, _ in labels:
                report["boxes"][c] += 1
            if len(sheet_items) < 400:
                sheet_items.append((frame, labels))
    lines = ["train: train/images", "val: valid/images", "names:"]
    lines += [f"  {i}: {n}" for i, n in enumerate(classes)]
    write_text_atomic(root / "data.yaml", "\n".join(lines) + "\n")
    # beside the dataset, not in it: it is a picture without a label file
    report["sheet"] = _contact_sheet(root.parent / f"{root.name}-check.jpg", sheet_items)
    report["boxes"] = dict(report["boxes"])
    for v in report["videos"].values():
        v["thrown_away"] = dict(v["thrown_away"])
    write_text_atomic(root / "report.json", json.dumps(report, indent=2, ensure_ascii=False))
    return report


def _mix_names(labels: list[Label], products: dict[str, UUID]) -> list[Label]:
    by_id = {str(sku): slug(name) for name, sku in products.items()}
    return [(by_id.get(c, c), b) for c, b in labels]


def _read_video(
    job: VideoJob,
    detector,
    every: float,
    min_change: float,
    limit: int,
    min_score: float,
    max_item_area: float,
) -> dict:
    cap = cv2.VideoCapture(str(job.path))
    if not cap.isOpened():
        raise KitError(f"{job.path.name} cannot be opened.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if not math.isfinite(fps) or fps <= 0:
        fps = 30.0
    pictures: list[tuple[int, np.ndarray, list[Label]]] = []
    thrown: Counter[str] = Counter()
    last: np.ndarray | None = None
    next_at = 0.0
    index = 0
    try:
        while len(pictures) < limit:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            t = index / fps
            index += 1
            if t + 1e-9 < next_at:
                continue
            next_at = t + every
            small = _small(frame)
            if last is not None and float(np.abs(small - last).mean()) < min_change:
                thrown["picture barely changed"] += 1
                continue
            last = small
            labels, why = label_picture(
                job,
                detector.detect(frame),
                frame,
                min_score=min_score,
                max_item_area=max_item_area,
            )
            if labels is None:
                thrown[why] += 1
                continue
            pictures.append((int(t * 1000), frame, labels))
    finally:
        cap.release()
    return {"pictures": pictures, "thrown": thrown}


_COLOURS = {"trolley": (40, 140, 255), "person": (200, 120, 0)}


def _contact_sheet(path: Path, items: list[tuple[np.ndarray, list[Label]]]) -> str | None:
    """A picture of up to 24 labelled pictures, to look at before training."""
    if not items:
        return None
    step = max(1, len(items) // 24)
    tiles = []
    for frame, labels in items[::step][:24]:
        img = cv2.resize(frame, (320, 180))
        for name, box in labels:
            c = _COLOURS.get(name, (60, 200, 60))
            cv2.rectangle(
                img,
                (int(box.x1 * 320), int(box.y1 * 180)),
                (int(box.x2 * 320), int(box.y2 * 180)),
                c,
                2,
            )
            cv2.putText(
                img,
                name[:14],
                (int(box.x1 * 320) + 2, int(box.y1 * 180) + 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                c,
                1,
            )
        tiles.append(img)
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i : i + 4]) for i in range(0, len(tiles), 4)]
    cv2.imwrite(str(path), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return path.name
