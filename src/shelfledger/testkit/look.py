"""Show what the detector finds in a few moments of a video, with its scores.

When something that is plainly in the picture is not tracked, the first question is whether the
detector sees it at all, and how sure it is. This runs the detector with a low threshold on the
pictures at the times you name and draws every box with its score (items red, people blue), so
a weak box (0.1 to 0.3) that the normal threshold hides becomes visible."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

from shelfledger.testkit.common import KitError
from shelfledger.testkit.overlay import PER_SHEET, TILE_W, _write
from shelfledger.testkit.video import _open

ITEM_COLOUR, PERSON_COLOUR = (0, 0, 255), (255, 80, 0)  # BGR


def parse_times(text: str) -> list[float]:
    """'20,21.5,22' -> [20.0, 21.5, 22.0]."""
    out: list[float] = []
    for part in str(text).split(","):
        try:
            value = float(part)
        except ValueError:
            raise KitError("--at looks like 20,21.5,22 (seconds, separated by commas).") from None
        if not math.isfinite(value) or value < 0:
            raise KitError("--at must be seconds, 0 or more.")
        out.append(value)
    if not out or len(out) > 60:
        raise KitError("Give between 1 and 60 times in --at.")
    return out


def draw_detections(image: np.ndarray, detections, caption: str) -> np.ndarray:
    h, w = image.shape[:2]
    out = image.copy()
    for d in detections:
        b = d.box
        p1, p2 = (int(b.x1 * w), int(b.y1 * h)), (int(b.x2 * w), int(b.y2 * h))
        colour = ITEM_COLOUR if d.role == "item" else PERSON_COLOUR
        cv2.rectangle(out, p1, p2, colour, 2)
        label = f"{d.role} {d.score:.2f}"
        cv2.putText(out, label, (p1[0], max(14, p1[1] - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    colour, 2)  # fmt: skip
    cv2.rectangle(out, (0, 0), (w, 26), (0, 0, 0), -1)
    cv2.putText(out, caption, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return cv2.resize(out, (TILE_W, max(1, int(h * TILE_W / w))))


def look_at_video(video: str | Path, detector, times: list[float], out: str | Path) -> list[Path]:
    """Write look-N.jpg sheets (6 pictures each) into `out`. Returns their paths."""
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = _open(video)
    tiles: list[np.ndarray] = []
    paths: list[Path] = []
    try:
        for t in times:
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            found = detector.detect(frame)
            items = sum(1 for d in found if d.role == "item")
            tiles.append(draw_detections(frame, found, f"t = {t:.1f} s   items: {items}"))
            if len(tiles) == PER_SHEET:
                paths.append(_write(out_dir, len(paths) + 1, tiles, prefix="look"))
                tiles = []
        if tiles:
            paths.append(_write(out_dir, len(paths) + 1, tiles, prefix="look"))
    finally:
        cap.release()
    if not paths:
        raise KitError("No pictures could be read from the video at those times.")
    return paths
