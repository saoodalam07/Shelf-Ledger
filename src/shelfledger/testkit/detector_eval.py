"""Measure a trained detector on labelled pictures, with the very code `shelfledger-vision run`
uses to read the model file. This also proves the exported file decodes the way the camera
side expects (class order, picture size, layout).

A found box counts as right when it has the same class as a hand-drawn box and overlaps it by
at least half (IoU 0.5); each hand-drawn box can be matched once. Pictures the model trained on
say little, so the numbers are given per split: use `test` (never shown to the model) first.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from shelfledger.testkit.training import (
    PICTURE_SUFFIXES,
    TrainingDataError,
    _split_of,
    label_path,
    read_class_names,
)

IOU_MATCH = 0.5
MIN_TRUTH_FOR_TRUST = 20  # fewer hand-drawn boxes than this and a percentage means little
XYXY = tuple[float, float, float, float]


class _Finds(Protocol):
    def detect(self, image: np.ndarray) -> list: ...


def iou(a: XYXY, b: XYXY) -> float:
    iw, ih = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match(truth: Sequence[XYXY], found: Sequence[tuple[XYXY, float]]) -> int:
    """How many found boxes are right. The most confident find picks first; a hand-drawn box
    is used up once matched, so two finds on one packet count as one right and one wrong."""
    free = list(range(len(truth)))
    right = 0
    for box, _score in sorted(found, key=lambda f: -f[1]):
        best, best_iou = None, IOU_MATCH
        for i in free:
            value = iou(box, truth[i])
            if value >= best_iou:
                best, best_iou = i, value
        if best is not None:
            free.remove(best)
            right += 1
    return right


def read_truth(label: Path, names: list[str]) -> dict[str, list[XYXY]]:
    boxes: dict[str, list[XYXY]] = {name: [] for name in names}
    if not label.is_file():
        return boxes
    for line in label.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        try:
            klass = int(parts[0])
            x, y, w, h = (float(v) for v in parts[1:])
        except ValueError:
            continue
        if 0 <= klass < len(names):
            boxes[names[klass]].append((x - w / 2, y - h / 2, x + w / 2, y + h / 2))
    return boxes


def _rate(num: int, den: int) -> float | None:
    return round(num / den, 3) if den else None


def evaluate(
    folder: str | Path,
    detector: _Finds,
    *,
    splits: Sequence[str] = ("valid", "test"),
    preview_dir: str | Path | None = None,
) -> dict:
    base = Path(folder)
    yaml_path = base / "data.yaml"
    if not yaml_path.is_file():
        raise TrainingDataError("No data.yaml in the dataset folder.")
    names = read_class_names(yaml_path.read_text(encoding="utf-8"))
    wanted = {"val" if s == "valid" else s for s in splits}
    pictures = sorted(
        p
        for p in base.rglob("*")
        if p.is_file() and p.suffix.lower() in PICTURE_SUFFIXES and _split_of(base, p) in wanted
    )
    if not pictures:
        raise TrainingDataError("No pictures in those splits.")
    totals: dict[str, dict[str, dict[str, int]]] = {}
    drawn: list[np.ndarray] = []
    for picture in pictures:
        image = cv2.imdecode(np.fromfile(str(picture), dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise TrainingDataError(f"{picture.name}: the picture cannot be read")
        split = _split_of(base, picture)
        truth = read_truth(label_path(picture), names)
        detections = detector.detect(image)
        for name in names:
            found = [(_xyxy(d.box), d.score) for d in detections if d.role == name]
            row = totals.setdefault(split, {}).setdefault(
                name, {"truth": 0, "found": 0, "right": 0}
            )
            row["truth"] += len(truth[name])
            row["found"] += len(found)
            row["right"] += match(truth[name], found)
        if preview_dir is not None:
            drawn.append(_tile(image, truth, detections, f"{split}/{picture.name[:40]}"))
    result: dict = {"iou": IOU_MATCH, "splits": {}, "notes": []}
    for split, per_class in sorted(totals.items()):
        shown = "valid" if split == "val" else split
        out = {}
        for name, row in per_class.items():
            out[name] = {
                "hand_drawn": row["truth"],
                "found": row["found"],
                "right": row["right"],
                "precision": _rate(row["right"], row["found"]),
                "recall": _rate(row["right"], row["truth"]),
            }
            if 0 < row["truth"] < MIN_TRUTH_FOR_TRUST:
                result["notes"].append(
                    f"{shown}/{name}: only {row['truth']} hand-drawn boxes, the percentages "
                    "mean little"
                )
        result["splits"][shown] = out
    if preview_dir is not None:
        result["preview_sheets"] = _write_sheets(drawn, Path(preview_dir))
    return result


def _xyxy(box) -> XYXY:
    return (box.x1, box.y1, box.x2, box.y2)


TILE_W, TILE_H = 480, 360


def _tile(image: np.ndarray, truth: dict, detections: list, caption: str) -> np.ndarray:
    scale = min(TILE_W / image.shape[1], TILE_H / image.shape[0])
    w, h = max(1, int(image.shape[1] * scale)), max(1, int(image.shape[0] * scale))
    image = cv2.resize(image, (w, h))
    for boxes in truth.values():  # hand-drawn: thin green
        for x1, y1, x2, y2 in boxes:
            cv2.rectangle(
                image, (int(x1 * w), int(y1 * h)), (int(x2 * w), int(y2 * h)), (0, 170, 0), 1
            )
    for d in detections:  # found: thick red, with the score
        p1, p2 = (int(d.box.x1 * w), int(d.box.y1 * h)), (int(d.box.x2 * w), int(d.box.y2 * h))
        cv2.rectangle(image, p1, p2, (0, 0, 230), 3)
        cv2.putText(
            image, f"{d.role} {d.score:.2f}", (p1[0] + 3, max(16, p1[1] + 16)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 230), 2, cv2.LINE_AA,
        )  # fmt: skip
    tile = np.full((TILE_H + 24, TILE_W, 3), 255, np.uint8)
    tile[:h, :w] = image
    cv2.putText(tile, caption, (4, TILE_H + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    return tile


def _write_sheets(tiles: list[np.ndarray], out: Path, per_sheet: int = 12, columns: int = 3) -> int:
    out.mkdir(parents=True, exist_ok=True)
    count = 0
    for start in range(0, len(tiles), per_sheet):
        chunk = list(tiles[start : start + per_sheet])
        while len(chunk) % columns:
            chunk.append(np.full_like(chunk[0], 255))
        rows = [np.hstack(chunk[i : i + columns]) for i in range(0, len(chunk), columns)]
        count += 1
        ok, encoded = cv2.imencode(".jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:  # pragma: no cover
            raise TrainingDataError("Could not write a sheet.")
        encoded.tofile(str(out / f"found-{count}.jpg"))
    return count
