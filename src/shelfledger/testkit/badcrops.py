"""Find cut-out packet pictures that are too poor to teach or test anything.

A picture in the gallery says "this is what product X looks like". A tiny, blurred or edge-on
picture says nothing a person could tell either, and it makes the recognition worse. This lists
them, and (only when asked) moves them to another folder, never deletes.

Three plain checks, each with a limit you can change:
  small    the short side is under `min_side` pixels
  narrow   the picture is more than `max_aspect` times longer than wide (an edge or a corner)
  blurred  the sharpness number (Laplacian variance at a fixed size) is under `min_sharp`
"""

from __future__ import annotations

import shutil
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from shelfledger.testkit.common import KitError

PICTURE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
MAX_PICTURES = 100_000


def measure(path: Path) -> tuple[int, int, float] | None:
    """(width, height, sharpness), or None when the picture cannot be read."""
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if image is None or image.size == 0:
        return None
    h, w = image.shape
    scale = 128 / max(h, w)
    small = cv2.resize(
        image, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA
    )
    return w, h, float(cv2.Laplacian(small, cv2.CV_64F).var())


def find_bad(
    folder: str | Path,
    *,
    min_side: int = 100,
    max_aspect: float = 2.2,
    min_sharp: float = 400.0,
    move_to: str | Path | None = None,
) -> dict:
    base = Path(folder)
    if not base.is_dir():
        raise KitError("The folder was not found.")
    if min_side < 1 or max_aspect < 1.0 or min_sharp < 0:
        raise KitError("Unusable limits.")
    pictures = sorted(p for p in base.rglob("*") if p.suffix.lower() in PICTURE_SUFFIXES)
    if len(pictures) > MAX_PICTURES:
        raise KitError("Too many pictures in that folder.")
    dest = Path(move_to) if move_to else None
    if dest is not None and base.resolve() in dest.resolve().parents:
        raise KitError("--move-to must be outside the folder being checked.")
    per_folder: dict[str, Counter[str]] = {}
    flagged: list[dict] = []
    for pic in pictures:
        key = str(pic.parent.relative_to(base)) or "."
        counts = per_folder.setdefault(key, Counter())
        counts["pictures"] += 1
        got = measure(pic)
        if got is None:
            reasons = ["unreadable"]
            w = h = 0
            sharp = 0.0
        else:
            w, h, sharp = got
            reasons = []
            if min(w, h) < min_side:
                reasons.append("small")
            if max(w, h) / max(1, min(w, h)) > max_aspect:
                reasons.append("narrow")
            if sharp < min_sharp:
                reasons.append("blurred")
        if not reasons:
            continue
        counts["flagged"] += 1
        for r in reasons:
            counts[r] += 1
        flagged.append(
            {
                "file": str(pic.relative_to(base)),
                "size": f"{w}x{h}",
                "sharpness": round(sharp, 1),
                "why": reasons,
            }
        )
        if dest is not None:
            target = dest / pic.relative_to(base)
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                raise KitError(f"{target} already exists. Use a new --move-to folder.")
            shutil.move(str(pic), str(target))
    return {
        "checked": len(pictures),
        "flagged": len(flagged),
        "moved_to": str(dest) if dest else None,
        "per_folder": {k: dict(v) for k, v in per_folder.items()},
        "files": flagged,
    }
