"""Draw first-guess boxes on pictures from videos, so a person only has to correct them.

Drawing every box by hand is the slow part of training. The trained YOLO26 detector already finds
most packets, baskets and people, so it draws the boxes (item, trolley, person) on pictures taken
from your videos. You then upload the folder to a labelling tool, fix the wrong or missing boxes
(above all: one box per packet when packets touch) and train again.

The pictures are chosen to be different from each other: one every `every` seconds, and only when
the picture has changed enough since the last one kept.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from shelfledger.testkit.common import KitError, write_text_atomic
from shelfledger.vision.types import Box

VIDEO_SUFFIXES = {".mp4", ".mov", ".m4v", ".avi", ".mkv"}
CLASSES = ("item", "trolley", "person")  # the class numbers 0, 1, 2 in the label files
MAX_VIDEOS = 500
_SAFE = re.compile(r"[^A-Za-z0-9_-]+")


def _line(klass: int, box: Box) -> str:
    b = box.clipped()
    return f"{klass} {(b.x1 + b.x2) / 2:.6f} {(b.y1 + b.y2) / 2:.6f} {b.w:.6f} {b.h:.6f}"


def _small(frame: np.ndarray) -> np.ndarray:
    return cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (64, 36)).astype(np.float32)


def find_videos(folder: str | Path, pattern: str = "*") -> list[Path]:
    base = Path(folder)
    if not base.is_dir():
        raise KitError("The videos folder was not found.")
    found = sorted(
        p for p in base.glob(pattern) if p.is_file() and p.suffix.lower() in VIDEO_SUFFIXES
    )
    if not found:
        raise KitError(f"No videos match '{pattern}' in that folder.")
    return found[:MAX_VIDEOS]


def prelabel_videos(
    folder: str | Path,
    out: str | Path,
    detector,
    *,
    pattern: str = "*",
    every: float = 0.5,
    min_change: float = 3.0,
    max_per_video: int = 300,
) -> dict:
    """Writes <out>/images, <out>/labels and <out>/data.yaml. Returns what was made."""
    if not (0.05 <= every <= 30.0 and 0.0 <= min_change <= 255.0 and 1 <= max_per_video <= 5000):
        raise KitError("Unusable --every, --min-change or --max-per-video.")
    root = Path(out)
    if root.exists() and any(root.iterdir()):
        raise KitError(f"{root} already has files. Choose a new folder name.")
    videos = find_videos(folder, pattern)
    (root / "images").mkdir(parents=True, exist_ok=True)
    (root / "labels").mkdir(parents=True, exist_ok=True)
    per_video: dict[str, dict] = {}
    for video in videos:
        per_video[video.name] = _one_video(
            video, root, detector, every=every, min_change=min_change, limit=max_per_video
        )
    names = "".join(f"  {i}: {n}\n" for i, n in enumerate(CLASSES))
    write_text_atomic(root / "data.yaml", f"path: .\ntrain: images\nval: images\nnames:\n{names}")
    totals: Counter[str] = Counter()
    for info in per_video.values():
        totals.update({k: v for k, v in info.items() if isinstance(v, int)})
    return {
        "folder": str(root),
        "videos": len(videos),
        "totals": dict(totals),
        "per_video": per_video,
    }


def _one_video(video: Path, root: Path, detector, *, every: float, min_change: float, limit: int):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise KitError(f"{video.name} cannot be opened.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if not math.isfinite(fps) or fps <= 0:
        fps = 30.0
    stem = _SAFE.sub("_", video.stem)[:60] or "video"
    info: Counter[str] = Counter()
    last = None
    next_at = 0.0
    index = 0
    try:
        while info["pictures"] < limit:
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
                continue
            last = small
            lines = []
            items = 0
            for det in detector.detect(frame):
                klass = CLASSES.index(det.role)
                lines.append(_line(klass, det.box))
                info[f"{CLASSES[klass]}_boxes"] += 1
                items += klass == 0
            name = f"{stem}_{int(t * 1000):07d}"
            cv2.imwrite(str(root / "images" / f"{name}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
            write_text_atomic(
                root / "labels" / f"{name}.txt", "\n".join(lines) + ("\n" if lines else "")
            )
            info["pictures"] += 1
            if items >= 2:
                info["pictures_with_2_or_more_items"] += 1
    finally:
        cap.release()
    return dict(info)
