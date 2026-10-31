"""Take still pictures out of a video, to label them and train the detector on them.

The detector only finds what it has seen: packets lying in an orange basket, packets stacked on
each other, hands in the way. So it must be shown pictures of exactly that, from the shop's own
camera. A fixed camera makes a long run of near-identical pictures while nothing moves; those add
labelling work and nothing else, so a picture is kept only when it differs enough from the last
one kept."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

from shelfledger.testkit.common import KitError
from shelfledger.testkit.video import _open

MAX_PICTURES = 2000


def _small(frame: np.ndarray) -> np.ndarray:
    return cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (64, 36)).astype(np.float32)


def extract_frames(
    video: str | Path,
    out: str | Path,
    *,
    every_seconds: float = 0.5,
    min_change: float = 3.0,
    start: float = 0.0,
    end: float | None = None,
    prefix: str | None = None,
    max_pictures: int = 300,
) -> dict:
    """Save pictures as `<prefix>-<milliseconds>.jpg` in `out`. Returns what was done."""
    if not isinstance(every_seconds, int | float) or not math.isfinite(every_seconds):
        raise KitError("--every must be a number of seconds.")
    if not 0.05 <= every_seconds <= 60:
        raise KitError("--every must be between 0.05 and 60 seconds.")
    if not math.isfinite(min_change) or min_change < 0:
        raise KitError("--min-change must be 0 or more (0 keeps every picture).")
    if not 1 <= max_pictures <= MAX_PICTURES:
        raise KitError(f"--max must be between 1 and {MAX_PICTURES}.")
    if start < 0 or (end is not None and end <= start):
        raise KitError("--start must be 0 or more and --end must come after it.")
    src = Path(video)
    folder = Path(out)
    cap = _open(src)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if not math.isfinite(fps) or fps <= 0:
        fps = 30.0
    stem = prefix or src.stem
    folder.mkdir(parents=True, exist_ok=True)
    looked, saved, skipped = 0, 0, 0
    last: np.ndarray | None = None
    next_at = start
    index = 0
    try:
        while saved < max_pictures:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            t = index / fps
            index += 1
            if end is not None and t > end:
                break
            if t + 1e-9 < next_at:
                continue
            next_at = t + every_seconds
            looked += 1
            small = _small(frame)
            if last is not None and float(np.abs(small - last).mean()) < min_change:
                skipped += 1
                continue
            name = folder / f"{stem}-{round(t * 1000):07d}.jpg"
            if not cv2.imwrite(str(name), frame):
                raise KitError(f"{name.name} could not be written.")
            last = small
            saved += 1
    finally:
        cap.release()
    if not saved:
        raise KitError("No pictures could be taken from the video in that time range.")
    return {
        "folder": str(folder),
        "looked_at": looked,
        "saved": saved,
        "skipped_as_unchanged": skipped,
    }
