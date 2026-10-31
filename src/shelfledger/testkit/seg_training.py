"""Helpers for training a YOLO26 detector from a Roboflow polygon export.

Plain Python only: the Colab notebook carries a copy of this file (after `training.py` and
`yolo_training.py`, whose helpers it uses), and the tests run it here.

The pictures were labelled with outlines (polygons), one per packet, with the product's name.
A box drawn around an outline touches the packet's edges and nothing else, so two packets that
touch get two boxes. This turns the outlines into such boxes and keeps the five classes apart
(each product, the trolley, a person). Three things are done on the way:

* tiny pieces and duplicates are dropped, and only the largest `trolley` of a picture is kept
  (the auto-labelling splits the basket's mesh into many small pieces);
* pictures are split into training and validation **by video**, never by picture, because
  frames of one video are near copies of each other and would flatter the validation score;
* the run options are written for both ways of naming: the detector says the product, or the
  detector only says "item" and the recognition step (Gemini) names it.
"""

from __future__ import annotations

import math
import random
import re
import shutil
from pathlib import Path

from shelfledger.testkit.training import (
    PICTURE_SUFFIXES,
    TrainingDataError,
    sha256_file,
)

SPECIAL_NAMES = ("trolley", "person")
MIN_AREA = 0.0005  # of the picture: a smaller piece is a speck, not a packet
DUPLICATE_IOU = 0.85
MIN_BOXES_TO_TRAIN = 30  # per class, over the whole dataset
_VIDEO_OF = (
    re.compile(r"^(.+?)_mp4-\d+"),  # Roboflow's frames of an uploaded video
    re.compile(r"^(.+?)[-_]\d+_jpg\.rf\."),
    re.compile(r"^(.+?)\.rf\."),
)

Box = tuple[float, float, float, float]  # x1, y1, x2, y2 in 0..1


def parse_label_line(line: str) -> tuple[int, Box] | None:
    """One line of a YOLO label file as (class number, tight box). Understands the polygon form
    (`class x1 y1 x2 y2 x3 y3 ...`) and the box form (`class cx cy w h`). None for anything else."""
    parts = line.split()
    if len(parts) < 5:
        return None
    try:
        cls = int(parts[0])
        values = [float(v) for v in parts[1:]]
    except ValueError:
        return None
    if cls < 0 or not all(math.isfinite(v) for v in values):
        return None
    if len(values) == 4:
        cx, cy, w, h = values
        xs, ys = [cx - w / 2, cx + w / 2], [cy - h / 2, cy + h / 2]
    elif len(values) >= 6 and len(values) % 2 == 0:
        xs, ys = values[0::2], values[1::2]
    else:
        return None
    x1, x2 = max(0.0, min(xs)), min(1.0, max(xs))
    y1, y2 = max(0.0, min(ys)), min(1.0, max(ys))
    if x2 <= x1 or y2 <= y1:
        return None
    return cls, (x1, y1, x2, y2)


def _area(b: Box) -> float:
    return (b[2] - b[0]) * (b[3] - b[1])


def _iou(a: Box, b: Box) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / (_area(a) + _area(b) - inter)


def clean_boxes(
    items: list[tuple[str, Box]], *, min_area: float = MIN_AREA, dropped: dict | None = None
) -> list[tuple[str, Box]]:
    """The boxes of one picture without specks, duplicates and the trolley's extra pieces."""
    drop = dropped if dropped is not None else {}

    def note(reason: str) -> None:
        drop[reason] = drop.get(reason, 0) + 1

    kept: list[tuple[str, Box]] = []
    for name, box in items:
        if _area(box) < min_area:
            note("too_small")
            continue
        kept.append((name, box))
    trolleys = [x for x in kept if x[0] == "trolley"]
    if len(trolleys) > 1:
        biggest = max(trolleys, key=lambda x: _area(x[1]))
        for t in trolleys:
            if t is not biggest:
                kept.remove(t)
                note("extra_trolley_piece")
    result: list[tuple[str, Box]] = []
    for name, box in sorted(kept, key=lambda x: -_area(x[1])):
        if any(n == name and _iou(box, b) >= DUPLICATE_IOU for n, b in result):
            note("duplicate")
            continue
        result.append((name, box))
    return result


def video_of(picture_name: str) -> str:
    """Which video a Roboflow picture came from (`tr-multi9_mp4-0004_jpg.rf.x.jpg` -> tr-multi9)."""
    for pattern in _VIDEO_OF:
        found = pattern.match(picture_name)
        if found:
            return found.group(1)
    return Path(picture_name).stem


def split_videos(
    videos: list[str], valid_share: float = 0.15, seed: int = 0, min_valid: int = 2
) -> tuple[list[str], list[str]]:
    """(training videos, validation videos). The same videos every time for the same seed."""
    unique = sorted(set(videos))
    if len(unique) < 4:
        raise TrainingDataError(
            f"Only {len(unique)} different videos: at least 4 are needed to keep some aside "
            "for checking."
        )
    order = unique[:]
    random.Random(seed).shuffle(order)
    count = min(len(unique) - 2, max(min_valid, round(len(unique) * valid_share)))
    return sorted(order[count:]), sorted(order[:count])


def _label_path(picture: Path) -> Path:
    parts = list(picture.parts)
    for i in range(len(parts) - 2, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            return Path(*parts).with_suffix(".txt")
    return picture.with_suffix(".txt")


def build_detection_dataset(
    src: str | Path,
    dst: str | Path,
    names: list[str],
    *,
    valid_share: float = 0.15,
    seed: int = 0,
    min_area: float = MIN_AREA,
) -> dict:
    """Roboflow's export (any split folders) -> `dst/train` and `dst/valid`, boxes from outlines,
    split by video. Returns what was done: pictures and boxes per class per split, the videos in
    each, what was dropped, and warnings."""
    if len(set(names)) != len(names):
        raise TrainingDataError("A class name is listed twice.")
    missing = [n for n in SPECIAL_NAMES if n not in names]
    if missing:
        raise TrainingDataError(f"The dataset has no '{missing[0]}' class.")
    root, out = Path(src), Path(dst)
    pictures = sorted(p for p in root.rglob("*") if p.suffix.lower() in PICTURE_SUFFIXES)
    if not pictures:
        raise TrainingDataError("No pictures found in the dataset.")
    by_video: dict[str, list[Path]] = {}
    for pic in pictures:
        by_video.setdefault(video_of(pic.name), []).append(pic)
    train_videos, valid_videos = split_videos(list(by_video), valid_share, seed)
    if out.exists():
        shutil.rmtree(out)
    dropped: dict[str, int] = {}
    report: dict = {
        "split": {s: {"pictures": 0, "boxes": {n: 0 for n in names}} for s in ("train", "valid")},
        "videos": {"train": train_videos, "valid": valid_videos},
        "dropped": dropped,
        "warnings": [],
    }
    for split, videos in (("train", train_videos), ("valid", valid_videos)):
        (out / split / "images").mkdir(parents=True)
        (out / split / "labels").mkdir(parents=True)
        for video in videos:
            for pic in by_video[video]:
                label = _label_path(pic)
                items: list[tuple[str, Box]] = []
                if label.is_file():
                    for line in label.read_text(encoding="utf-8").splitlines():
                        parsed = parse_label_line(line)
                        if parsed is None:
                            if line.strip():
                                dropped["unreadable_line"] = dropped.get("unreadable_line", 0) + 1
                            continue
                        cls, box = parsed
                        if cls >= len(names):
                            dropped["unknown_class"] = dropped.get("unknown_class", 0) + 1
                            continue
                        items.append((names[cls], box))
                cleaned = clean_boxes(items, min_area=min_area, dropped=dropped)
                shutil.copyfile(pic, out / split / "images" / pic.name)
                rows = []
                for name, (x1, y1, x2, y2) in cleaned:
                    rows.append(
                        f"{names.index(name)} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} "
                        f"{x2 - x1:.6f} {y2 - y1:.6f}"
                    )
                    report["split"][split]["boxes"][name] += 1
                (out / split / "labels" / (pic.stem + ".txt")).write_text(
                    "\n".join(rows) + ("\n" if rows else ""), encoding="utf-8"
                )
                report["split"][split]["pictures"] += 1
    for name in names:
        total = sum(report["split"][s]["boxes"][name] for s in ("train", "valid"))
        if total < MIN_BOXES_TO_TRAIN:
            report["warnings"].append(f"'{name}' has only {total} boxes: too few to learn it.")
        if report["split"]["valid"]["boxes"][name] == 0:
            report["warnings"].append(
                f"'{name}' is not in any validation video: its score will be missing."
            )
    return report


def write_data_yaml(dst: str | Path, names: list[str]) -> Path:
    path = Path(dst) / "data.yaml"
    lines = [f"path: {Path(dst).resolve()}", "train: train/images", "val: valid/images"]
    lines.append(f"nc: {len(names)}")
    lines.append("names:")
    lines += [f"  {i}: {n}" for i, n in enumerate(names)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def products_of(names: list[str]) -> list[str]:
    return [n for n in names if n not in SPECIAL_NAMES]


def item_options(onnx_path: str | Path, names: list[str], size: int, layout: str) -> str:
    """Run options when the detector only says "item" and Gemini names the product."""
    classes = ",".join(f"{i}={n if n in SPECIAL_NAMES else 'item'}" for i, n in enumerate(names))
    return _options(onnx_path, classes, size, layout)


def name_options(onnx_path: str | Path, names: list[str], size: int, layout: str) -> str:
    """Run options when the detector itself says which product a packet is."""
    products = ",".join(f"{i}={n}" for i, n in enumerate(names) if n not in SPECIAL_NAMES)
    special = ",".join(f"{i}={n}" for i, n in enumerate(names) if n in SPECIAL_NAMES)
    return _options(onnx_path, special, size, layout) + f" --product-classes {products}"


def _options(onnx_path: str | Path, classes: str, size: int, layout: str) -> str:
    if layout not in ("xyxy", "yolo"):
        raise TrainingDataError("The layout must be xyxy or yolo.")
    return (
        f"--detector {Path(onnx_path).name} --detector-sha256 {sha256_file(onnx_path)} "
        f"--classes {classes} --detector-layout {layout} --detector-size {size}x{size}"
    )
