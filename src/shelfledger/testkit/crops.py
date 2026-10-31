"""Cut the packets out of whole photos with the detector.

The camera side never looks at a whole photo: it looks at the small piece of the frame inside
each box the detector found. A gallery built from whole photos (table, basket, hands and all)
therefore describes something the camera will never show it. Cutting the photos with the same
detector, the same way, makes the gallery and the live pictures look alike.

Input folders look like the output of `organize-photos` (one folder per product, or `_unknown`);
the output has the same folders, holding the cut pieces.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from shelfledger.testkit.common import KitError
from shelfledger.testkit.training import PICTURE_SUFFIXES

MAX_PHOTOS = 20_000
MIN_SIDE_PIXELS = 24  # a smaller piece says nothing about a packet
MAX_REPORTED = 30


def choose(detections: list, min_score: float):
    """The biggest item the detector is fairly sure of. The biggest, not the most confident:
    on a large packet the detector also boxes its logo or an edge, and those pieces are small."""
    items = [d for d in detections if d.role == "item" and d.score >= min_score]
    if not items:
        return None
    return max(items, key=lambda d: (d.box.w * d.box.h, d.score))


def cut(image: np.ndarray, box, margin: float) -> np.ndarray | None:
    h, w = image.shape[:2]
    mx, my = box.w * margin, box.h * margin
    x1 = max(0, int((box.x1 - mx) * w))
    y1 = max(0, int((box.y1 - my) * h))
    x2 = min(w, int(round((box.x2 + mx) * w)))
    y2 = min(h, int(round((box.y2 + my) * h)))
    if x2 - x1 < MIN_SIDE_PIXELS or y2 - y1 < MIN_SIDE_PIXELS:
        return None
    return image[y1:y2, x1:x2]


def crop_photos(
    source: str | Path,
    out: str | Path,
    detector,
    *,
    min_score: float = 0.4,
    margin: float = 0.03,
) -> dict:
    src, dst = Path(source), Path(out)
    if not src.is_dir():
        raise KitError(f"The photo folder {src.name} was not found.")
    if src.resolve() == dst.resolve() or dst.resolve().is_relative_to(src.resolve()):
        raise KitError("The output folder must be a different folder, outside the photo folder.")
    if not 0.0 < min_score < 1.0 or not 0.0 <= margin <= 0.5:
        raise KitError("min-score must be between 0 and 1, margin between 0 and 0.5.")
    pictures = sorted(
        p for p in src.rglob("*") if p.is_file() and p.suffix.lower() in PICTURE_SUFFIXES
    )
    if not pictures:
        raise KitError("No pictures (.jpg .png .bmp) in the photo folder.")
    if len(pictures) > MAX_PHOTOS:
        raise KitError(f"More than {MAX_PHOTOS} pictures.")
    per_folder: dict[str, dict[str, int]] = {}
    skipped: list[str] = []
    for picture in pictures:
        relative = picture.relative_to(src)
        folder = relative.parts[0] if len(relative.parts) > 1 else "."
        row = per_folder.setdefault(folder, {"photos": 0, "cut": 0})
        row["photos"] += 1
        image = cv2.imdecode(np.fromfile(str(picture), dtype=np.uint8), cv2.IMREAD_COLOR)
        piece = None
        if image is not None:
            chosen = choose(detector.detect(image), min_score)
            piece = cut(image, chosen.box, margin) if chosen is not None else None
        if piece is None:
            skipped.append(relative.as_posix())
            continue
        target = dst / relative.with_suffix(".jpg")
        target.parent.mkdir(parents=True, exist_ok=True)
        ok, encoded = cv2.imencode(".jpg", piece, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not ok:  # pragma: no cover
            raise KitError("Could not write a picture.")
        encoded.tofile(str(target))
        row["cut"] += 1
    cut_count = sum(r["cut"] for r in per_folder.values())
    return {
        "photos": len(pictures),
        "cut": cut_count,
        "skipped": len(skipped),
        "skipped_names": skipped[:MAX_REPORTED],
        "per_folder": per_folder,
        "min_score": min_score,
    }


# ------------------------------------------------------------------ from a video of one product

MAX_VIDEO_FRAMES = 300_000


def crop_video(
    video: str | Path,
    out: str | Path,
    sku: object,
    detector,
    *,
    every_seconds: float = 0.4,
    min_score: float = 0.5,
    margin: float = 0.03,
    start_fraction: float = 0.0,
    end_fraction: float = 1.0,
    max_crops: int = 300,
) -> dict:
    """Cut the packet out of a few frames a second of a video that shows ONE product, into
    out/<sku>/<video name>-<frame number>.jpg. `start_fraction`/`end_fraction` take just a part
    of the video (by time), so one part can enrol and a later part can calibrate: neighbouring
    frames look alike, and calibrating on the frames just enrolled would flatter the result."""
    path = Path(video)
    if not path.is_file():
        raise KitError(f"The video file {path.name} was not found.")
    if not (every_seconds > 0 and 0.0 < min_score < 1.0 and 0.0 <= margin <= 0.5):
        raise KitError("every must be above 0, min-score between 0 and 1, margin up to 0.5.")
    if not (0.0 <= start_fraction < end_fraction <= 1.0) or max_crops < 1:
        raise KitError("The part of the video must satisfy 0 <= start < end <= 1.")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise KitError(f"Could not read pictures from {path.name}.")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        if not 1.0 <= fps <= 240.0:
            fps = 30.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total <= 0:
            raise KitError(f"{path.name} does not say how long it is; cannot take a part of it.")
        first, last = int(total * start_fraction), int(total * end_fraction)
        step = max(1, round(every_seconds * fps))
        target = Path(out) / str(sku)
        sampled = cut_count = 0
        index = -1
        while index < min(last, MAX_VIDEO_FRAMES) - 1:
            ok, frame = cap.read()
            if not ok:
                break
            index += 1
            if index < first or (index - first) % step:
                continue
            sampled += 1
            chosen = choose(detector.detect(frame), min_score)
            piece = cut(frame, chosen.box, margin) if chosen is not None else None
            if piece is None:
                continue
            target.mkdir(parents=True, exist_ok=True)
            ok, encoded = cv2.imencode(".jpg", piece, [cv2.IMWRITE_JPEG_QUALITY, 95])
            if not ok:  # pragma: no cover
                raise KitError("Could not write a picture.")
            encoded.tofile(str(target / f"{path.stem}-{index:06d}.jpg"))
            cut_count += 1
            if cut_count >= max_crops:
                break
    finally:
        cap.release()
    if cut_count == 0:
        raise KitError(
            f"No packet was found in any of {sampled} frames of {path.name}. Is the product in "
            "view, and is the detector the right one?"
        )
    return {
        "video": path.name,
        "frames_looked_at": sampled,
        "cut": cut_count,
        "no_packet_found": sampled - cut_count,
        "folder": str(target),
    }
